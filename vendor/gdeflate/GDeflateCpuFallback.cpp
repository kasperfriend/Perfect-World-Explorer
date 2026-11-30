/*
 * GDeflate CPU fallback for the world-page cache.
 *
 * Copyright (c) 2020-2022 NVIDIA Corporation & Affiliates.
 * Copyright (c) Microsoft Corporation.
 * SPDX-License-Identifier: Apache-2.0
 *
 * This file validates the public GDeflate tile stream before calling the
 * upstream CPU reference decoder. The extra padded output allocation is
 * deliberate: the reference decoder writes one complete 64 KiB tile even
 * when the final tile contains fewer meaningful bytes.
 */
#include "GDeflate.h"
#include "TileStream.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

extern "C" int pwe_gdeflate_reference_decompress(
    const void* source,
    size_t source_size,
    void* destination,
    size_t destination_capacity) noexcept {
    if (source == nullptr || destination == nullptr ||
        source_size < sizeof(GDeflate::TileStream) ||
        destination_capacity == 0 ||
        destination_capacity > 64u * 64u * 1024u) {
        return 0;
    }

    try {
        const auto* input = static_cast<const std::uint8_t*>(source);
        const auto* header =
            reinterpret_cast<const GDeflate::TileStream*>(input);
        if (!header->IsValid() || header->id != GDeflate::kGDeflateId ||
            header->tileSizeIdx != 1 || header->reserved1 != 0) {
            return 0;
        }

        constexpr size_t kTileBytes = GDeflate::kDefaultTileSize;
        const size_t tile_count =
            (destination_capacity + kTileBytes - 1) / kTileBytes;
        if (tile_count == 0 || tile_count > GDeflate::TileStream::kMaxTiles ||
            header->numTiles != tile_count ||
            header->lastTileSize != destination_capacity % kTileBytes ||
            header->GetUncompressedSize() != destination_capacity) {
            return 0;
        }

        const size_t offsets_bytes = tile_count * sizeof(std::uint32_t);
        if (offsets_bytes > source_size - sizeof(GDeflate::TileStream)) {
            return 0;
        }
        const size_t payload_size =
            source_size - sizeof(GDeflate::TileStream) - offsets_bytes;
        if (payload_size == 0) {
            return 0;
        }

        const auto* offsets = reinterpret_cast<const std::uint32_t*>(
            input + sizeof(GDeflate::TileStream));
        const size_t last_tile_size = offsets[0];
    // The leading offset stores the compressed size of the final tile, not
    // an uncompressed tile length. A compressed tile can exceed 64 KiB.
        if (last_tile_size == 0 || last_tile_size > payload_size) {
            return 0;
        }

        if (tile_count == 1) {
            if (last_tile_size != payload_size) {
                return 0;
            }
        } else {
            std::uint32_t previous = 0;
            for (size_t i = 1; i < tile_count; ++i) {
                const std::uint32_t offset = offsets[i];
                if (offset <= previous || offset >= payload_size) {
                    return 0;
                }
                previous = offset;
            }
            if (static_cast<size_t>(previous) + last_tile_size != payload_size) {
                return 0;
            }
        }

        const size_t padded_size = tile_count * kTileBytes;
        std::vector<std::uint8_t> padded(padded_size);
        if (!GDeflate::Decompress(
                padded.data(), padded.size(), input, source_size, 1)) {
            return 0;
        }
        std::memcpy(destination, padded.data(), destination_capacity);
        return 1;
    } catch (...) {
        return 0;
    }
}
