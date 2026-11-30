# Third-Party Notices

Perfect World Explorer is licensed **GPL-2.0-or-later** (see [LICENSE](LICENSE)).

This file covers the GPU-upscaling and frame-generation SDK technologies that
Settings → Graphics can use. The runtime DLLs of **all three** vendors are
vendored in `sdk/` under the licenses below (AMD FidelityFX, Intel XeSS/XeLL,
NVIDIA DLSS/NGX) and are staged into every viewer package; each DLL's license
text ships beside it. See
[README](README.md#upscaling-and-frame-generation-optional) and
[docs/blockers.md](docs/blockers.md).

Versions below are the ones this build was documented against at the time of
writing. They were **not** downloaded, compiled against or executed in the
build environment. When you download an SDK you get whatever version the
vendor serves; check the license file that comes **inside** your download —
it, not this page, is authoritative for your copy.

## NVIDIA Real-time Denoisers (NRD)

**Pinned upstream:** NVIDIA-RTX/NRD commit `5a28bc77a81d47915c87a6e883559926730733ab`
(repository: https://github.com/NVIDIA-RTX/NRD/tree/5a28bc77a81d47915c87a6e883559926730733ab).
This is the immutable source revision inspected for this integration. The NRD
API and shader permutations must be treated as revision-specific; do not
silently track `master`. This pin is the integration target for REBLUR specular
and SIGMA shadow denoising. REBLUR diffuse is not enabled unless Raywatcher is
changed to output a separate noisy diffuse-radiance signal.

**License:** NVIDIA RTX SDKs License, supplied by upstream as
`LICENSE.txt` (not MIT). The exact license text is already present in this
repository as `sdk/NVIDIA_DLSS-SDK-LICENSE.txt`; it is the same NVIDIA RTX
SDKs License used by NRD. Copyright remains with NVIDIA Corporation and its
licensors. The license grants use of the SDK and distribution of incorporated
object-code materials subject to its distribution requirements; source-code
modifications/derivatives must carry NVIDIA's required notice:
"This software contains source code provided by NVIDIA Corporation."
The license also contains restrictions on standalone redistribution,
sublicensing, open-source relicensing, and downstream terms. Keep the
upstream license text unmodified beside any NRD SDK files, preserve all
copyright notices, and do not describe NRD as MIT or relicense its files under
GPL. Keep NRD separately identified as a third-party component and ensure any
packaging/distribution route complies with the upstream terms; this notice is
attribution, not a substitute for accepting or complying with the license.

**Integration status:** the Raywatcher toggle and settings persistence are
present, but the native DX12 NRD backend is not complete. No NRD SDK source,
compiled library, or shader bytecode is currently included or staged. The
toggle therefore remains a safe no-op with the existing denoiser retained.
The pinned release is the target for the remaining implementation; it is not
claimed as integrated or runtime-verified.

## GDeflate CPU reference decoder

The portable world-page cache reader vendors the CPU GDeflate decompressor
from Microsoft's DirectStorage repository at commit
`9352da00f98764ac9f2768e424dacc2cac7cd66d` (files under
`GDeflate/GDeflate/`). The reference decoder source is licensed under
Apache-2.0; its upstream license text is preserved as
`vendor/gdeflate/LICENSE`.

The decoder uses the GDeflate decompression implementation from NVIDIA's
libdeflate fork at commit
`8ba9502fb30d2bf728592d121f0d402e40c8cb05`. The upstream libdeflate
copyright and dual MIT/Apache-2.0 license notice is preserved verbatim in
`vendor/gdeflate/libdeflate-COPYING`. The vendored subset is limited to
decompression, common helpers and CPU feature detection; it does not include
the compressor. DirectStorage's CPU codec remains the preferred Windows
decoder when available, while this bundled decoder provides the portable
fallback when DirectStorage is absent or its codec rejects a block.

The wrapper in `vendor/gdeflate/GDeflateCpuFallback.cpp` is project code.
It validates tile counts, offsets, payload bounds and the expected output
length before calling the reference decoder. It allocates a padded final
tile because the upstream decoder writes complete 64 KiB tiles. The source
is compiled for native targets; WebAssembly builds omit the native decoder.

## How to supply the SDKs

1. Obtain the SDK from the vendor (links below) and accept its license.
2. Copy the relevant DLLs into **one** of:
   - `sdk\` next to `Perfect-World-Explorer.exe`,
   - the folder named by the `PW_UPSCALER_SDK_DIR` environment variable,
   - the folder set in `viewer-settings.txt` as `upscale_sdk_dir=<path>`
     (the Graphics tab has no text box for it yet; edit the file while the
     viewer is closed). Restart the viewer afterwards.
3. Run `perfect-world-explorer --diagnose-upscale --sdk-dir <path>`
   and `perfect-world-explorer --diagnose-framegen --sdk-dir <path>`
   to see what was detected.
4. `.gitignore` ignores `*.dll` and `/sdk/`, then un-ignores exactly the
   vendored sets described below (AMD FidelityFX, Intel XeSS/XeSS-FG/XeLL and
   NVIDIA `nvngx_dlss.dll` / `nvngx_dlssg.dll` / `nvngx_dlssd.dll` and the
   AMD denoiser `amd_fidelityfx_denoiser_dx12.dll` Raywatcher's
   reconstruction providers load) plus the headers and licenses
   that go with them. Nothing else under `sdk/` can be committed — in
   particular no Streamline `sl.*.dll`.
   `tools/package-windows.ps1` stages only those allowlisted files, and
   `tools/verify-vendor-sdks.py` fails if the allowlist, the probe in
   `src/main.rs` and the loaders in `src/xess/`, `src/fsr/` and `src/dlss/`
   ever disagree.

Expected file names probed (names vary between SDK releases; the diagnostics
print exactly which names were found):

| SDK component | Probed file name(s) |
|---|---|
| DLSS Super Resolution | `nvngx_dlss.dll` |
| DLSS Frame Generation | `nvngx_dlssg.dll` |
| DLSS Ray Reconstruction (Raywatcher) | `nvngx_dlssd.dll` |
| NVIDIA Streamline (host) | `sl.interposer.dll` |
| AMD FSR API loader (DX12) | `amd_fidelityfx_loader_dx12.dll` |
| AMD FSR upscaler (FSR Upscaling 4 / FSR 3 / FSR 2) | `amd_fidelityfx_upscaler_dx12.dll` |
| AMD FSR Frame Generation (FG 4 / FG Swapchain 4 / FSR 3 FG) | `amd_fidelityfx_framegeneration_dx12.dll` |
| AMD FSR Ray Regeneration (FFX denoiser; Raywatcher) | `amd_fidelityfx_denoiser_dx12.dll` |
| Intel XeSS | `libxess.dll` |
| Intel XeSS Frame Generation | `libxess_fg.dll` |
| Intel XeLL (low latency, mandatory for XeSS Frame Generation) | `libxell.dll` |

## NVIDIA DLSS Super Resolution / DLSS Frame Generation

- **What it is:** NVIDIA's temporal neural upscalers and frame interpolator
  for RTX GPUs. DLSS Super Resolution raises internal render resolution; DLAA
  runs DLSS at native resolution; DLSS Frame Generation synthesises a
  presented frame between each rendered frame.
- **License:** proprietary, not open source. The unmodified runtime DLLs are
  redistributed under the **NVIDIA RTX SDKs License**, the text of which is
  vendored verbatim at [`sdk/NVIDIA_DLSS-SDK-LICENSE.txt`](sdk/NVIDIA_DLSS-SDK-LICENSE.txt)
  and shipped inside every package next to the binaries.
- **Redistribution:** both DLLs are taken unmodified from the official
  [NVIDIA/DLSS](https://github.com/NVIDIA/DLSS) repository, directory
  `lib/Windows_x86_64/rel/`, and are staged into the package by
  `tools/package-windows.ps1` together with that license text. No other NVIDIA
  binary is redistributed: Streamline (`sl.*.dll`) and every other `nvngx*.dll`
  are still refused by both the ignore rules and the packaging script.
- **Provenance and integrity:** recorded in
  [`tools/verify-vendor-sdks.py`](tools/verify-vendor-sdks.py), which checks
  the size, the SHA-256 and the export table of each DLL on every CI run:

  | File | Source | Size | SHA-256 |
  |---|---|---|---|
  | `nvngx_dlss.dll` | `NVIDIA/DLSS` `lib/Windows_x86_64/rel/` (git blob `23c4672e…`) | 58,956,912 B | `d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e` |
  | `nvngx_dlssg.dll` | `NVIDIA/DLSS` `lib/Windows_x86_64/rel/` (git blob `71b8070c…`) | 7,506,544 B | `8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7` |
  | `nvngx_dlssd.dll` | `NVIDIA/DLSS` `lib/Windows_x86_64/rel/` (git blob `36efb789…`), ray reconstruction | 48,343,664 B | `b49435ae346f227feafe7bbe937d88277ea0ee7323975ec06488f377fdb46cee` |

  The matching SDK headers (`nvsdk_ngx*.h`, NGX API version `0x15` = 1.5.0)
  are vendored under `sdk/include/nvidia/` for review; the viewer names the
  DLLs and lets NGX Core load them, driving them through NGX's snippet ABI, so
  no NVIDIA SDK library is linked in.
- **Attribution:** "NVIDIA", "DLSS", "DLSS Super Resolution", "DLSS Frame
  Generation", "DLAA" and the NVIDIA logo are trademarks and/or registered
  trademarks of NVIDIA Corporation. "DLSS" technology is powered by NVIDIA RTX.
- **Where to get it:** <https://github.com/NVIDIA/DLSS> (the same repository the
  vendored files came from); the registered-developer SDK page remains
  <https://developer.nvidia.com/rtx/dlss>.

## AMD FidelityFX SDK — FSR (upscaling) and FSR Frame Generation

- **What it is:** AMD's open-source upscaler and frame-interpolation
  technology, part of the AMD FSR SDK. One DX12 upscaler DLL provides AMD
  FSR Upscaling 4 (4.1.2), FSR 3.1.6 and FSR 2; one DX12 frame-generation
  DLL provides FSR Frame Generation 4.0.2, FSR Frame Generation (Swapchain)
  4.0.0 and FSR 3 frame generation (3.1.7). Works on AMD, NVIDIA and Intel
  GPUs. (FSR 1 is EASU/RCAS shaders, not a DLL; it is not part of this SDK — see the FSR 1 notice below.)
- **License:** AMD FSR SDK v2.4.0 (`Kits/FidelityFX/docs/license.md`).
  The signed binaries (`signedbin/*.dll`) are expressly excepted from the
  SDK's binary-only terms and are covered by the following MIT-style
  permission, reproduced verbatim by this notice:

  "Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
  Permission is hereby granted, free of charge, to any person obtaining a
  copy of this software and associated documentation files (the "Software"),
  to deal in the Software without restriction, including without limitation
  the rights to use, copy, modify, merge, publish, distribute, sublicense,
  and/or sell copies of the Software, and to permit persons to whom the
  Software is furnished to do so, subject to the following condition:
  The above copyright notice and this permission notice shall be included
  in all copies or substantial portions of the Software."

  (The remainder of the SDK — samples, tools, documentation and source files
  not listed in the SDK's exception list — is redistributed **binary-only**,
  with no reverse engineering/decompilation/disassembly, and this notice
  reproduces those restrictions: they do not apply to the signed binaries
  shipped here.) The full SDK license text ships in this repository as
  `sdk/AMD_FidelityFX-SDK-2.4.0-LICENSE.md`.
- **Redistribution:** **INCLUDED.** The following signed binaries are
  committed to this repository under `sdk/` and are staged into every
  release package produced by `tools/package-windows.ps1`:

  | File | SHA256 | Size |
  |---|---|---|
  | `sdk/amd_fidelityfx_loader_dx12.dll` | `e2191d3c0828be45eb8affd4e3ec0378f2293adc345b772a7170edcf3b021ecb` | 39,184 bytes |
  | `sdk/amd_fidelityfx_upscaler_dx12.dll` | `aad4fccccb29084a655f9a4f9f613bd22c8c03fb4a0f8840148cc6543b4ccace` | 57,664,272 bytes |
  | `sdk/amd_fidelityfx_framegeneration_dx12.dll` | `e6843252f58b0341a0d80f6a20bc0d840643ee95bc48c22cac08745344577bb6` | 29,679,376 bytes |
  | `sdk/amd_fidelityfx_denoiser_dx12.dll` | `4ca5182d5c8a855441e0c82673716e4776f9afcfadfdb4225d2fc6113b0f853c` | 8,993,552 bytes |

  They are signed by AMD and are MIT-style licensed, so committing and
  redistributing them with this notice is permitted. The loader DLL is
  required at runtime; the effect DLLs are dispatched through it. The Intel
  and NVIDIA runtime DLLs are vendored too, each under its own license (see
  the sections below), and the packaging script stages exactly those files.
- **Attribution:** "FidelityFX", "FSR", "FidelityFX Super Resolution" are
  trademarks of Advanced Micro Devices, Inc.
- **Where to get it:** <https://gpuopen.com/fidelityfx-sdk/> and
  <https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK> (minimal
  packaged release, `v2.4.0.zip`). The DLLs live under
  `Kits/FidelityFX/signedbin/` inside the SDK archive.
- **Version documented against:** AMD FSR SDK v2.4.0 (FSR Upscaling 4.1.2,
  FSR 3.1.6 upscaling, FSR Frame Generation 4.0.2 / Swapchain 4.0.0 / FSR 3
  FG 3.1.7). Not verified on hardware in this build environment. Earlier
  SDK 1.x DLL names (`ffx_*.dll`) are deprecated by AMD and are no longer
  probed.

## AMD FidelityFX Super Resolution 1 (EASU + RCAS)

- **What it is:** AMD's FSR 1 spatial upscaler. This build ships a scalar
  WGSL port of the EASU (edge-adaptive spatial upsampler) and RCAS (robust
  contrast-adaptive sharpening) passes in `src/fsr1.wgsl` and
  `src/fsr1_gpu.rs`. It is **not** part of the FidelityFX SDK and needs no
  vendor binary; the Graphics tab lists it as "FSR 1 (EASU + RCAS)".
- **License:** MIT License.
  Derived from GPUOpen-Effects/FidelityFX-FSR, `ffx-fsr/ffx_fsr1.h`.
  Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.
  The copyright, permission and warranty notice in that header are
  reproduced here:

  "Permission is hereby granted, free of charge, to any person obtaining a
  copy of this software and associated documentation files (the
  "Software"), to deal in the Software without restriction, including
  without limitation the rights to use, copy, modify, merge, publish,
  distribute, sublicense, and/or sell copies of the Software, and to permit
  persons to whom the Software is furnished to do so, subject to the
  following conditions:
  The above copyright notice and this permission notice shall be included
  in all copies or substantial portions of the Software."

  The scalar (non-gather4) formulation, the WGSL syntax and the integration
  are this project's work; the algorithm, constants and structure follow
  the AMD reference closely enough to be considered a derivative work.
- **Attribution:** "FidelityFX Super Resolution" is a trademark of Advanced
  Micro Devices, Inc.
- **Where to get it:** <https://gpuopen.com/fidelityfx-fsr/> and
  <https://github.com/GPUOpen-Effects/FidelityFX-FSR>.
- **Version documented against:** FSR 1.0 (ffx_fsr1.h, 2021). Not verified
  on hardware in this build environment.

## Intel XeSS / XeSS Frame Generation

- **What it is:** Intel's temporal upscaler and frame interpolator. Native on
  Intel Arc (XMX matrix cores); runs on other GPUs with Shader Model 6.4
  through a DP4a fallback path. XeSS Frame Generation (`libxess_fg.dll`)
  creates its own proxy swapchain for the window, paces real and interpolated
  frames, and requires a XeLL (Intel Xe Low Latency, `libxell.dll`) context on
  every GPU — Intel or otherwise — which the application must create, mark
  and sleep per frame.
- **License:** Intel Simplified Software License (October 2022).
  The full license text is vendored in this repository as
  `sdk/Intel_XeSS-SDK-3.0.2-LICENSE.txt` and permits redistribution with the
  notice preserved. (The previously referenced MIT `LICENSE` file no longer
  exists in the SDK v3.0.2 release; the Intel Simplified Software License
  governs the SDK.)
- **Redistribution:** permitted by the Intel Simplified Software License with
  the notice preserved, and **the three binaries are committed to this
  repository** under `sdk/` (they are the same files Intel publishes in the
  `XeSS_SDK_3.0.2.zip` release, unmodified — the license forbids any
  modification). The copyright notice and terms travel with them as
  `sdk/Intel_XeSS-SDK-3.0.2-LICENSE.txt`, and the SDK's third-party terms as
  `sdk/Intel_XeSS-SDK-3.0.2-third-party-programs.txt`.
  `tools/package-windows.ps1` stages all three into every package's `sdk/`
  folder next to the executable.

  | File | Bytes | SHA-256 |
  |---|---|---|
  | `sdk/libxess.dll` | 77,795,704 | `251659dd84a3e84de67c886a4186e01f3eca49b00641906fe38bb6b807e5d5b7` |
  | `sdk/libxess_fg.dll` | 22,957,432 | `ec5e0c65e075570c6ede72618bb666d0be0c2e10b2ea9762c0fe8cb8e375ab27` |
  | `sdk/libxell.dll` | 415,368 | `d2030dcd694fda8f2ec7e044b13e6db8f0b56d4ba9113a5efad334e3f3ded8c7` |

  `python3 tools/verify-vendor-sdks.py` re-checks those hashes, the PE export
  tables (every symbol the viewer resolves with `GetProcAddress`) and the
  numeric constants against the vendored headers.
- **Attribution:** "XeSS", "XeLL" and "Intel Arc" are trademarks of Intel
  Corporation. Intel XeSS SR technology.
- **Where it comes from:** the official `v3.0.2` release of the XeSS SDK —
  <https://github.com/intel/xess/releases/tag/v3.0.2> (asset `XeSS_SDK_3.0.2.zip`;
  the `bin/` folder of the same tree is served as
  <https://codeload.github.com/intel/xess/tar.gz/refs/tags/v3.0.2>). To update,
  copy `libxess.dll`, `libxess_fg.dll` and `libxell.dll` from that `bin/` folder
  into `sdk/` and refresh the hashes above (see `sdk/SDK_GOES_HERE.txt`).
  Intel's XeSS topic page:
  <https://www.intel.com/content/www/us/en/developer/topic/technology/xess.html>.
- **Version documented against:** Intel XeSS SDK **3.0.2** (XeSS Super
  Resolution, XeSS Frame Generation, XeLL). Unverified in this build
  environment — the CI runner has no GPU. XeSS Frame Generation is only
  exposed with XeSS upscaling or none — cross-vendor frame-generation
  pairings are not documented by Intel and are not offered.

## Everything else

- The viewer's own code: GPL-2.0-or-later. This project is not affiliated
  with or endorsed by NVIDIA, AMD, Intel or Perfect World.
- Rust dependencies: see `Cargo.lock`; most are permissively licensed
  (MIT/Apache-2.0/BSD/Zlib). Build-time tooling (DXC/V-slim toolchain if you
  add one for a native port) is not part of this repository.
- The Windows CI runner uses Mesa lavapipe for headless GPU checks; it is not
  distributed with the viewer.
- The game client, its DLLs, archives, extracted assets and derived caches
  are **not** included in, or redistributable as part of, this project.
- `Modules/Walker` and `Modules/Populator` are part of this project (GPL-2.0).


## Microsoft DirectStorage GDeflate CPU reference decoder

The optional cache CPU fallback vendors the GDeflate CPU reference decoder
from Microsoft/DirectStorage at commit
`9352da00f98764ac9f2768e424dacc2cac7cd66d`, under
`vendor/gdeflate/`. The decoder source is distributed under Apache License
2.0; the license text and NVIDIA/Microsoft copyright notices are retained in
`vendor/gdeflate/LICENSE`. The GDeflate reference decoder depends on the
NVIDIA libdeflate fork pinned by the upstream DirectStorage repository at
submodule commit `8ba9502fb30d2bf728592d121f0d402e40c8cb05`. Its upstream
license file is retained as `vendor/gdeflate/libdeflate-COPYING`: libdeflate
files carry the original MIT license, with the NVIDIA GDeflate modifications
also carrying Apache-2.0 SPDX notices. The copied source headers retain their
upstream notices. The project builds only the GDeflate decompression, allocator,
and CPU-feature source required by this fallback; the optional DirectStorage
runtime remains a separate path.
