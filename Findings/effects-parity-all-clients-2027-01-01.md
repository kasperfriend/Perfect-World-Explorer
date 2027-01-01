# GFX parser parity across 13 retail clients

Measured by parsing every `.gfx` root in every staged `element/gfx.pck` with
`gfx_file::parse`. No root is skipped and unknown keys remain hard errors.

## Corpus result

| Client | Roots | Parsed | Refused |
|---|---:|---:|---:|
| pw142 (E:/PWE) | 5,459 | 5,457 | 2 |
| pw131_e10_t55 | 1,875 | 1,874 | 1 |
| pw136_e12_t56 | 2,071 | 2,070 | 1 |
| pw139_e13_t59 | 2,071 | 2,070 | 1 |
| pw144_e70_t105 | 9,462 | 9,460 | 2 |
| pw148_e85_t108 | 9,615 | 9,613 | 2 |
| pw152_e127_t121 | 14,958 | 14,956 | 2 |
| pw155_e159_t129 | 17,566 | 17,564 | 2 |
| pw166_e268_t176 | 30,248 | 30,246 | 2 |
| pw172_e340_t187 | 35,022 | 35,020 | 2 |
| pw178_e402_t194 | 40,039 | 40,037 | 2 |
| pw180_e531_t198 | 41,238 | 41,236 | 2 |
| pw184_e585_t223 | 43,308 | 43,306 | 2 |
| **Total** | **252,932** | **252,909** | **23** |

Before this pass 176,122 roots failed. The 23 remaining refusals are authored
records, not reader gaps:

- 13 × `gfx/人物/技能/羽芒/翼击击中.gfx` is a 4-byte `MOXT` stub.
- 10 × `gfx/sgc/刺客_致盲_技能击中.gfx` declares `MOXTVersion: 4`, below the
  client's own effect container gate (24).

## Grammar extended

- Root header, version-gated: `ShakePeriod` and `ShakeByDistance` (90),
  `ShakeCamBlur` and `ShakeCamPixOff` (100), `ShakeCamAttenu` (124), and
  `SkipTime` (112) as an integer millisecond value.
- Element keys added across versions 86..124, including the HLSL block,
  animation tracks, `SurfaceUseParentDir`, `ScreenSpace`, `SoftEdge`,
  `UseInnerLight`, grid animation keys, and the newer shared tail keys.
- Class 150/152 specifications carry their own `StartTime` after `DestNum`;
  only a `StartTime` directly before `KEYPOINTCOUNT` is the element clock.
- CtrlType 113 (`JitterPos`, `JitterVelocity`, `JitterFactor`) is parsed and
  carried; its per-frame displacement law is not modelled yet.
- Pixel-shader blocks accept empty `ShaderFile`/`ShaderTex` (constants-only
  shaders are authored that way).
- MSVC CRT non-finite float tokens (`-1.#IND00`, `-1.#QNAN0`, `1.#INF`):
  non-finite quaternions become identity, non-finite grid vertices parse and
  the renderer skips those cells.
- Grid vertex rows, including the version-101+ `keyNumber` /
  `GridAnimationLines` base64 animation rows, are tokenized separately.
- `TexRow: 0` / `TexCol: 0` are accepted as authored (the player clamps to 1).
- Grid cap raised to 512×512 with a 65,536-vertex ceiling; path count cap
  raised to 4,096.
- Version ceiling raised from the SDK's 103 to the measured corpus maximum
  124, removing the per-root warning for newer clients.
