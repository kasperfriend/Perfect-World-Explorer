// Thin, optional bridge to Microsoft's DirectStorage system-memory queue.
// SDK headers/runtime are supplied by the developer, not redistributed here.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dstorage.h>
#include <string>

using DStorageGetFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
using DStorageCreateCompressionCodecFn = HRESULT(WINAPI*)(DSTORAGE_COMPRESSION_FORMAT, UINT32, REFIID, void**);

namespace {
SRWLOCK g_factory_lock = SRWLOCK_INIT;
HMODULE g_runtime = nullptr;
IDStorageFactory* g_factory = nullptr;
bool g_factory_attempted = false;
std::wstring g_sdk_runtime_directory;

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

IDStorageCompressionCodec* create_gdeflate_codec() {
    if (!get_factory() || !g_runtime) return nullptr;
    auto createCodec = reinterpret_cast<DStorageCreateCompressionCodecFn>(
        GetProcAddress(g_runtime, "DStorageCreateCompressionCodec"));
    if (!createCodec) return nullptr;
    IDStorageCompressionCodec* codec = nullptr;
    if (FAILED(createCodec(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE, 0,
                           __uuidof(IDStorageCompressionCodec),
                           reinterpret_cast<void**>(&codec)))) {
        return nullptr;
    }
    return codec;
}

// Each calling thread owns its own queue. This keeps request completion/error
// records isolated while allowing independent asset-loader threads to issue
// and wait for reads concurrently; a process-global queue lock must never be
// held across a storage wait.
struct ThreadQueue {
    IDStorageQueue1* queue = nullptr;
    HANDLE event = nullptr;

    bool initialize(IDStorageFactory* factory) {
        if (queue && event) return true;
        DSTORAGE_QUEUE_DESC desc{};
        desc.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        desc.Capacity = DSTORAGE_MIN_QUEUE_CAPACITY;
        desc.Priority = DSTORAGE_PRIORITY_NORMAL;
        desc.Name = "Perfect World Explorer CPU reads";
        // A null device selects the DirectStorage system-memory destination queue.
        if (FAILED(factory->CreateQueue(&desc, __uuidof(IDStorageQueue1),
                                        reinterpret_cast<void**>(&queue)))) {
            queue = nullptr;
            return false;
        }
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event) {
            queue->Release();
            queue = nullptr;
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

// Submit several independent ranges before waiting. The caller groups entries
// from one archive, so one file open and one queue submit cover the whole batch.
extern "C" __declspec(dllexport) int __cdecl pwe_dstorage_read_batch(
    const wchar_t* path, const PweDStorageRange* ranges, unsigned int count) {
    if (!path || !ranges || count == 0 || count > DSTORAGE_MIN_QUEUE_CAPACITY) return 0;

    IDStorageFactory* factory = get_factory();
    if (!factory || !g_thread_queue.initialize(factory)) return 0;

    IDStorageFile* file = nullptr;
    if (FAILED(factory->OpenFile(path, __uuidof(IDStorageFile),
                                 reinterpret_cast<void**>(&file)))) {
        return 0;
    }

    for (unsigned int i = 0; i < count; ++i) {
        if (!ranges[i].output || ranges[i].size == 0) {
            file->Release();
            return 0;
        }
        DSTORAGE_REQUEST request{};
        request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
        request.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
        request.Source.File.Source = file;
        request.Source.File.Offset = ranges[i].offset;
        request.Source.File.Size = ranges[i].size;
        request.Destination.Memory.Buffer = ranges[i].output;
        request.Destination.Memory.Size = ranges[i].size;
        request.UncompressedSize = ranges[i].size;
        g_thread_queue.queue->EnqueueRequest(&request);
    }
    g_thread_queue.queue->EnqueueSetEvent(g_thread_queue.event);
    g_thread_queue.queue->Submit();
    const bool completed = WaitForSingleObject(g_thread_queue.event, INFINITE) == WAIT_OBJECT_0;

    bool succeeded = false;
    if (completed) {
        DSTORAGE_ERROR_RECORD errors{};
        g_thread_queue.queue->RetrieveErrorRecord(&errors);
        succeeded = errors.FailureCount == 0;
    }
    file->Release();
    return succeeded ? 1 : 0;
}

extern "C" __declspec(dllexport) int __cdecl pwe_dstorage_read(
    const wchar_t* path, unsigned long long offset, unsigned int size, void* output) {
    const PweDStorageRange range{offset, size, output};
    return pwe_dstorage_read_batch(path, &range, 1);
}



// Device-backed DirectStorage GPU GDeflate path. The destination is a D3D12
// buffer created on the same device as the queue. DirectStorage leaves it in
// COMMON after completion, so wgpu can transition/copy it on its own queue.
extern "C" __declspec(dllexport) int __cdecl pwe_dstorage_gpu_decompress_file(
    const wchar_t* path,
    ID3D12Resource* destination,
    unsigned long long source_offset,
    unsigned int source_size,
    unsigned long long destination_offset,
    unsigned int uncompressed_size,
    unsigned int* support_flags,
    long* result_hresult) {
    if (support_flags) *support_flags = 0;
    if (result_hresult) *result_hresult = E_INVALIDARG;
    if (!path || !destination || source_size == 0 || uncompressed_size == 0 ||
        !support_flags || !result_hresult) return 0;

    const D3D12_RESOURCE_DESC resource_desc = destination->GetDesc();
    if (resource_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
        destination_offset > resource_desc.Width ||
        static_cast<unsigned long long>(uncompressed_size) >
            resource_desc.Width - destination_offset) {
        *result_hresult = E_INVALIDARG;
        return 0;
    }

    ID3D12Device* device = nullptr;
    HRESULT hr = destination->GetDevice(__uuidof(ID3D12Device),
                                        reinterpret_cast<void**>(&device));
    if (FAILED(hr) || !device) {
        *result_hresult = FAILED(hr) ? hr : E_NOINTERFACE;
        return 0;
    }

    IDStorageFactory* factory = get_factory();
    if (!factory) {
        device->Release();
        *result_hresult = HRESULT_FROM_WIN32(ERROR_MOD_NOT_FOUND);
        return 0;
    }

    DSTORAGE_QUEUE_DESC desc{};
    desc.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
    desc.Capacity = DSTORAGE_MIN_QUEUE_CAPACITY;
    desc.Priority = DSTORAGE_PRIORITY_NORMAL;
    desc.Name = "Perfect World Explorer world-page GPU GDeflate";
    desc.Device = device;

    IDStorageQueue2* queue = nullptr;
    hr = factory->CreateQueue(&desc, __uuidof(IDStorageQueue2),
                              reinterpret_cast<void**>(&queue));
    if (FAILED(hr) || !queue) {
        device->Release();
        *result_hresult = FAILED(hr) ? hr : E_NOINTERFACE;
        return 0;
    }

    const DSTORAGE_COMPRESSION_SUPPORT support =
        queue->GetCompressionSupport(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE);
    *support_flags = static_cast<unsigned int>(support);
    if ((support & (DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED |
                    DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK)) == 0) {
        queue->Release();
        device->Release();
        *result_hresult = HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED);
        return 0;
    }

    IDStorageFile* file = nullptr;
    hr = factory->OpenFile(path, __uuidof(IDStorageFile),
                           reinterpret_cast<void**>(&file));
    if (FAILED(hr) || !file) {
        queue->Release();
        device->Release();
        *result_hresult = FAILED(hr) ? hr : E_FAIL;
        return 0;
    }

    IDStorageStatusArray* status = nullptr;
    hr = factory->CreateStatusArray(1, "PWE GDeflate GPU status",
                                   __uuidof(IDStorageStatusArray),
                                   reinterpret_cast<void**>(&status));
    if (FAILED(hr) || !status) {
        file->Release();
        queue->Release();
        device->Release();
        *result_hresult = FAILED(hr) ? hr : E_FAIL;
        return 0;
    }

    HANDLE completion = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!completion) {
        *result_hresult = HRESULT_FROM_WIN32(GetLastError());
        status->Release();
        file->Release();
        queue->Release();
        device->Release();
        return 0;
    }

    DSTORAGE_REQUEST request{};
    request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
    request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
    request.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_GDEFLATE;
    request.Source.File.Source = file;
    request.Source.File.Offset = source_offset;
    request.Source.File.Size = source_size;
    request.Destination.Buffer.Resource = destination;
    request.Destination.Buffer.Offset = destination_offset;
    request.Destination.Buffer.Size = uncompressed_size;
    request.UncompressedSize = uncompressed_size;

    queue->EnqueueRequest(&request);
    queue->EnqueueStatus(status, 0);
    queue->EnqueueSetEvent(completion);
    queue->Submit();

    const DWORD wait_result = WaitForSingleObject(completion, INFINITE);
    if (wait_result == WAIT_OBJECT_0) {
        hr = status->GetHResult(0);
    } else {
        hr = HRESULT_FROM_WIN32(GetLastError());
    }
    *result_hresult = hr;

    CloseHandle(completion);
    status->Release();
    file->Release();
    queue->Release();
    device->Release();
    return SUCCEEDED(hr) ? 1 : 0;
}


struct PweDStorageGpuRange {
    unsigned long long source_offset;
    unsigned int source_size;
    unsigned long long destination_offset;
    unsigned int uncompressed_size;
};

// One queue/status completion covers every independently compressed block in
// the page. Blocks are written to non-overlapping offsets of the same default
// heap buffer; the caller copies the completed buffer through wgpu afterwards.
extern "C" __declspec(dllexport) int __cdecl pwe_dstorage_gpu_decompress_file_batch(
    const wchar_t* path,
    ID3D12Resource* destination,
    const PweDStorageGpuRange* ranges,
    unsigned int count,
    unsigned int* support_flags,
    long* result_hresult) {
    if (support_flags) *support_flags = 0;
    if (result_hresult) *result_hresult = E_INVALIDARG;
    if (!path || !destination || !ranges || count == 0 ||
        count > 64 || !support_flags || !result_hresult) return 0;

    const D3D12_RESOURCE_DESC resource_desc = destination->GetDesc();
    if (resource_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        *result_hresult = E_INVALIDARG;
        return 0;
    }
    for (unsigned int i = 0; i < count; ++i) {
        if (ranges[i].source_size == 0 || ranges[i].uncompressed_size == 0 ||
            ranges[i].destination_offset > resource_desc.Width ||
            static_cast<unsigned long long>(ranges[i].uncompressed_size) >
                resource_desc.Width - ranges[i].destination_offset) {
            *result_hresult = E_INVALIDARG;
            return 0;
        }
    }

    ID3D12Device* device = nullptr;
    HRESULT hr = destination->GetDevice(__uuidof(ID3D12Device),
                                        reinterpret_cast<void**>(&device));
    if (FAILED(hr) || !device) {
        *result_hresult = FAILED(hr) ? hr : E_NOINTERFACE;
        return 0;
    }

    IDStorageFactory* factory = get_factory();
    if (!factory) {
        device->Release();
        *result_hresult = HRESULT_FROM_WIN32(ERROR_MOD_NOT_FOUND);
        return 0;
    }

    DSTORAGE_QUEUE_DESC desc{};
    desc.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
    desc.Capacity = DSTORAGE_MIN_QUEUE_CAPACITY;
    desc.Priority = DSTORAGE_PRIORITY_NORMAL;
    desc.Name = "Perfect World Explorer world-page GPU GDeflate";
    desc.Device = device;

    IDStorageQueue2* queue = nullptr;
    hr = factory->CreateQueue(&desc, __uuidof(IDStorageQueue2),
                              reinterpret_cast<void**>(&queue));
    if (FAILED(hr) || !queue) {
        device->Release();
        *result_hresult = FAILED(hr) ? hr : E_NOINTERFACE;
        return 0;
    }

    const DSTORAGE_COMPRESSION_SUPPORT support =
        queue->GetCompressionSupport(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE);
    *support_flags = static_cast<unsigned int>(support);
    if ((support & (DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED |
                    DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK)) == 0) {
        queue->Release();
        device->Release();
        *result_hresult = HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED);
        return 0;
    }

    IDStorageFile* file = nullptr;
    hr = factory->OpenFile(path, __uuidof(IDStorageFile),
                           reinterpret_cast<void**>(&file));
    if (FAILED(hr) || !file) {
        queue->Release();
        device->Release();
        *result_hresult = FAILED(hr) ? hr : E_FAIL;
        return 0;
    }

    IDStorageStatusArray* status = nullptr;
    hr = factory->CreateStatusArray(1, "PWE GDeflate GPU page status",
                                   __uuidof(IDStorageStatusArray),
                                   reinterpret_cast<void**>(&status));
    if (FAILED(hr) || !status) {
        file->Release();
        queue->Release();
        device->Release();
        *result_hresult = FAILED(hr) ? hr : E_FAIL;
        return 0;
    }

    HANDLE completion = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!completion) {
        *result_hresult = HRESULT_FROM_WIN32(GetLastError());
        status->Release();
        file->Release();
        queue->Release();
        device->Release();
        return 0;
    }

    for (unsigned int i = 0; i < count; ++i) {
        DSTORAGE_REQUEST request{};
        request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
        request.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_GDEFLATE;
        request.Source.File.Source = file;
        request.Source.File.Offset = ranges[i].source_offset;
        request.Source.File.Size = ranges[i].source_size;
        request.Destination.Buffer.Resource = destination;
        request.Destination.Buffer.Offset = ranges[i].destination_offset;
        request.Destination.Buffer.Size = ranges[i].uncompressed_size;
        request.UncompressedSize = ranges[i].uncompressed_size;
        queue->EnqueueRequest(&request);
    }
    queue->EnqueueStatus(status, 0);
    queue->EnqueueSetEvent(completion);
    queue->Submit();

    const DWORD wait_result = WaitForSingleObject(completion, INFINITE);
    if (wait_result == WAIT_OBJECT_0) {
        hr = status->GetHResult(0);
    } else {
        hr = HRESULT_FROM_WIN32(GetLastError());
    }
    *result_hresult = hr;

    CloseHandle(completion);
    status->Release();
    file->Release();
    queue->Release();
    device->Release();
    return SUCCEEDED(hr) ? 1 : 0;
}

// GDeflate CPU codec bridge. These methods deliberately use the public
// DirectStorage 1.4 codec API from dstorage.h rather than private symbols.
// They provide the deterministic CPU encode/decode fallback used by the
// derived world-page cache; GPU queue submission is a separate device-backed
// path and is not implied by the presence of this codec.
extern "C" __declspec(dllexport) size_t __cdecl pwe_dstorage_gdeflate_bound(
    size_t uncompressed_size) {
    IDStorageCompressionCodec* codec = create_gdeflate_codec();
    if (!codec) return 0;
    const size_t bound = codec->CompressBufferBound(uncompressed_size);
    codec->Release();
    return bound;
}

extern "C" __declspec(dllexport) int __cdecl pwe_dstorage_gdeflate_compress(
    const void* source, size_t source_size, void* destination,
    size_t destination_capacity, size_t* destination_size) {
    if (!source || !destination || !destination_size || source_size == 0) return 0;
    *destination_size = 0;
    IDStorageCompressionCodec* codec = create_gdeflate_codec();
    if (!codec) return 0;
    const HRESULT hr = codec->CompressBuffer(
        source, source_size, DSTORAGE_COMPRESSION_DEFAULT,
        destination, destination_capacity, destination_size);
    codec->Release();
    return SUCCEEDED(hr) && *destination_size <= destination_capacity ? 1 : 0;
}

extern "C" __declspec(dllexport) int __cdecl pwe_dstorage_gdeflate_decompress(
    const void* source, size_t source_size, void* destination,
    size_t destination_capacity, size_t* destination_size) {
    if (!source || !destination || !destination_size || source_size == 0) return 0;
    *destination_size = 0;
    IDStorageCompressionCodec* codec = create_gdeflate_codec();
    if (!codec) return 0;
    const HRESULT hr = codec->DecompressBuffer(
        source, source_size, destination, destination_capacity, destination_size);
    codec->Release();
    return SUCCEEDED(hr) && *destination_size <= destination_capacity ? 1 : 0;
}
