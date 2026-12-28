// Thin, optional bridge to Microsoft's DirectStorage system-memory queue.
// SDK headers/runtime are supplied by the developer, not redistributed here.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dstorage.h>
#include <algorithm>
#include <string>
#include <unordered_map>

using DStorageGetFactoryFn = HRESULT(WINAPI*)(REFIID, void**);

namespace {
constexpr unsigned int PWE_TARGET_QUEUE_CAPACITY = 1024;
constexpr unsigned int PWE_MAX_CACHED_FILES = 64;

SRWLOCK g_factory_lock = SRWLOCK_INIT;
HMODULE g_runtime = nullptr;
IDStorageFactory* g_factory = nullptr;
bool g_factory_attempted = false;
std::wstring g_sdk_runtime_directory;

// Persistent IDStorageFile* cache keyed by canonical wide path. Eliminates
// repeated OpenFile/Release kernel transitions on every archive batch read.
SRWLOCK g_file_cache_lock = SRWLOCK_INIT;
std::unordered_map<std::wstring, IDStorageFile*> g_file_cache;

unsigned int chosen_queue_capacity() {
    return std::max(
        static_cast<unsigned int>(DSTORAGE_MIN_QUEUE_CAPACITY),
        std::min(static_cast<unsigned int>(DSTORAGE_MAX_QUEUE_CAPACITY),
                 PWE_TARGET_QUEUE_CAPACITY));
}

bool initialize_factory() {
    if (g_factory_attempted) return g_factory != nullptr;
    g_factory_attempted = true;

    // Prefer the portable package's side-by-side runtime, then the pinned
    // repository SDK runtime directory supplied by build.rs, then a system
    // installation. Failure leaves the caller on normal file I/O.
    g_runtime = LoadLibraryExW(
        L"dstorage.dll", nullptr, LOAD_LIBRARY_SEARCH_APPLICATION_DIR);
    if (!g_runtime && !g_sdk_runtime_directory.empty()) {
        std::wstring runtime_path = g_sdk_runtime_directory;
        if (runtime_path.back() != L'\\' && runtime_path.back() != L'/') {
            runtime_path.push_back(L'\\');
        }
        runtime_path += L"dstorage.dll";
        g_runtime = LoadLibraryExW(
            runtime_path.c_str(), nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    }
    if (!g_runtime) {
        g_runtime = LoadLibraryExW(
            L"dstorage.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    if (!g_runtime) return false;
    auto getFactory = reinterpret_cast<DStorageGetFactoryFn>(
        GetProcAddress(g_runtime, "DStorageGetFactory"));
    if (!getFactory || FAILED(getFactory(__uuidof(IDStorageFactory),
                                         reinterpret_cast<void**>(&g_factory)))) {
        g_factory = nullptr;
        return false;
    }
    return true;
}

IDStorageFactory* get_factory() {
    AcquireSRWLockExclusive(&g_factory_lock);
    const bool ready = initialize_factory();
    IDStorageFactory* factory = ready ? g_factory : nullptr;
    ReleaseSRWLockExclusive(&g_factory_lock);
    return factory;
}

IDStorageFile* acquire_file(IDStorageFactory* factory, const wchar_t* path) {
    const std::wstring key(path);
    AcquireSRWLockShared(&g_file_cache_lock);
    auto it = g_file_cache.find(key);
    if (it != g_file_cache.end() && it->second) {
        it->second->AddRef();
        IDStorageFile* cached = it->second;
        ReleaseSRWLockShared(&g_file_cache_lock);
        return cached;
    }
    ReleaseSRWLockShared(&g_file_cache_lock);

    IDStorageFile* opened = nullptr;
    if (FAILED(factory->OpenFile(path, __uuidof(IDStorageFile),
                                 reinterpret_cast<void**>(&opened)))) {
        return nullptr;
    }

    AcquireSRWLockExclusive(&g_file_cache_lock);
    auto inserted = g_file_cache.find(key);
    if (inserted != g_file_cache.end() && inserted->second) {
        inserted->second->AddRef();
        IDStorageFile* winner = inserted->second;
        ReleaseSRWLockExclusive(&g_file_cache_lock);
        opened->Release();
        return winner;
    }
    if (g_file_cache.size() >= PWE_MAX_CACHED_FILES) {
        auto victim = g_file_cache.begin();
        if (victim->second) victim->second->Release();
        g_file_cache.erase(victim);
    }
    opened->AddRef();
    g_file_cache.emplace(key, opened);
    ReleaseSRWLockExclusive(&g_file_cache_lock);
    return opened;
}

// Each calling thread owns its own high-depth queue. This keeps request
// completion/error records isolated while allowing independent asset-loader
// threads to issue and wait for deep NVMe batches concurrently.
struct ThreadQueue {
    IDStorageQueue1* queue = nullptr;
    HANDLE event = nullptr;
    unsigned int capacity = 0;

    bool initialize(IDStorageFactory* factory) {
        if (queue && event) return true;
        capacity = chosen_queue_capacity();
        DSTORAGE_QUEUE_DESC desc{};
        desc.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        desc.Capacity = static_cast<UINT16>(capacity);
        desc.Priority = DSTORAGE_PRIORITY_HIGH;
        desc.Name = "Perfect World Explorer CPU reads";
        // A null device selects the DirectStorage system-memory destination queue.
        if (FAILED(factory->CreateQueue(&desc, __uuidof(IDStorageQueue1),
                                        reinterpret_cast<void**>(&queue)))) {
            // Fall back to minimum capacity if a runtime rejects the larger queue.
            desc.Capacity = DSTORAGE_MIN_QUEUE_CAPACITY;
            desc.Priority = DSTORAGE_PRIORITY_NORMAL;
            capacity = DSTORAGE_MIN_QUEUE_CAPACITY;
            if (FAILED(factory->CreateQueue(&desc, __uuidof(IDStorageQueue1),
                                            reinterpret_cast<void**>(&queue)))) {
                queue = nullptr;
                capacity = 0;
                return false;
            }
        }
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event) {
            queue->Release();
            queue = nullptr;
            capacity = 0;
            return false;
        }
        return true;
    }

    ~ThreadQueue() {
        if (queue) queue->Release();
        if (event) CloseHandle(event);
    }
};

thread_local ThreadQueue g_thread_queue;
} // namespace

struct PweDStorageRange {
    unsigned long long offset;
    unsigned int size;
    void* output;
};

extern "C" __declspec(dllexport) void __cdecl pwe_dstorage_set_runtime_dir(
    const wchar_t* directory) {
    AcquireSRWLockExclusive(&g_factory_lock);
    if (!g_factory_attempted && directory) g_sdk_runtime_directory = directory;
    ReleaseSRWLockExclusive(&g_factory_lock);
}

extern "C" __declspec(dllexport) void __cdecl pwe_dstorage_clear_file_cache() {
    AcquireSRWLockExclusive(&g_file_cache_lock);
    for (auto& entry : g_file_cache) {
        if (entry.second) entry.second->Release();
    }
    g_file_cache.clear();
    ReleaseSRWLockExclusive(&g_file_cache_lock);
}

// Submit up to queue capacity independent ranges per DirectStorage submit/wait.
// Uses the persistent IDStorageFile* cache so repeated archive batches skip
// OpenFile/Release overhead.
extern "C" __declspec(dllexport) int __cdecl pwe_dstorage_read_batch(
    const wchar_t* path, const PweDStorageRange* ranges, unsigned int count) {
    if (!path || !ranges || count == 0) return 0;

    IDStorageFactory* factory = get_factory();
    if (!factory || !g_thread_queue.initialize(factory)) return 0;

    IDStorageFile* file = acquire_file(factory, path);
    if (!file) return 0;

    const unsigned int max_chunk = g_thread_queue.capacity;
    bool succeeded = true;
    for (unsigned int start = 0; start < count && succeeded; start += max_chunk) {
        const unsigned int chunk = std::min(max_chunk, count - start);
        for (unsigned int i = 0; i < chunk; ++i) {
            const auto& r = ranges[start + i];
            if (!r.output || r.size == 0) {
                file->Release();
                return 0;
            }
            DSTORAGE_REQUEST request{};
            request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
            request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
            request.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
            request.Source.File.Source = file;
            request.Source.File.Offset = r.offset;
            request.Source.File.Size = r.size;
            request.Destination.Memory.Buffer = r.output;
            request.Destination.Memory.Size = r.size;
            request.UncompressedSize = r.size;
            g_thread_queue.queue->EnqueueRequest(&request);
        }
        g_thread_queue.queue->EnqueueSetEvent(g_thread_queue.event);
        g_thread_queue.queue->Submit();
        const bool completed =
            WaitForSingleObject(g_thread_queue.event, INFINITE) == WAIT_OBJECT_0;
        if (completed) {
            DSTORAGE_ERROR_RECORD errors{};
            g_thread_queue.queue->RetrieveErrorRecord(&errors);
            succeeded = errors.FailureCount == 0;
        } else {
            succeeded = false;
        }
    }
    file->Release();
    return succeeded ? 1 : 0;
}

extern "C" __declspec(dllexport) int __cdecl pwe_dstorage_read(
    const wchar_t* path, unsigned long long offset, unsigned int size, void* output) {
    const PweDStorageRange range{offset, size, output};
    return pwe_dstorage_read_batch(path, &range, 1);
}
