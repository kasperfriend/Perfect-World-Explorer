# Cross-version reading matrix

What this viewer can actually read, per retail client version, measured rather
than assumed. Every number below comes from running the shipped readers over
files taken from those clients; nothing here is inferred from a version number.

The clients cannot be launched in the environment these measurements were taken
in (no Wine, no GPU path), so "reads X" always means *the Rust reader consumed
the file and produced these counts*, not *the game rendered it*.

## How to reproduce

```
tools/offline_harness.sh matrix    # one row per staged client
tools/offline_harness.sh pck       # every entry of every pack, decoded
tools/offline_harness.sh content   # the files inside them, by owning reader
tools/offline_harness.sh scene     # every .ecwld
tools/offline_harness.sh gfx       # GFX containers (file, decal, light) + tests
```

Each mode takes a directory argument, defaults to `google_drive/clients` (or
`google_drive/packs`), and exits non-zero if anything fails to read. They are
the same readers the application uses — no probe code is duplicated.

## Client coverage

| | 1.3.1 | 1.3.6 | 1.4.2 | 1.4.4 | 1.5.2 |
|---|---|---|---|---|---|
| `elementclient.exe` | — | — | **1.4.2**, fingerprint match | — | unnamed build, PE32 |
| `elements.data` | v10 | v12 | v27 | v70 | v127 |
| `tasks.data` | v55 | v56 | v75 | v105 | v121 |
| `gfx.pck` | 3765 entries | 3499 entries | — | — | — |
| `configs.pck` | — | 66 entries | — | 92 entries | 89 entries |
| `shaders.pck` | — | — | — | — | 371 entries |
| `script.pck` | — | — | — | — | 2 entries |
| `.ecwld` scenery | — | — | — | a37 ✓ | a07 ✓ |
| water areas | — | — | — | a37: 3 | a07: 1 |

A dash means that file was not staged in the measured corpus, **not** that the
reader fails on it. `elements.data`/`tasks.data` rows are the revisions declared
in their headers. For `elements.data`, the displayed version is the low 16-bit
revision (for example, v27); the full header word also carries a separate family
marker. Walker's Character Designer reads the native v27 layout, dedicated
v7/v156/v159 layouts, and schema-driven layouts for selected revisions through
v190. The Librarian's own record-table reader remains v27-only. Every bundled
Character Designer layout is exercised against a synthetic fixture. The
Walker diagnostic corpus now includes real client files for v10/v12/v13/v70/
v85/v127, v159 and v268-v585.

Three new raw binaries validate additional list encodings and catalogue fields:

- **v268:** all 337 sections, including TALK_PROC, consumed to exact EOF. This
  client uses size-prefixed uncompressed lists; each list's serialized record
  stride is read from the file rather than assumed from the schema. The sample
  check covers the first, middle and last IDs in Walker's weapon, armor,
  fashion, face, flight, mount, NPC, monster and class tables.
- **v402:** all 403 fixed tables plus TALK_PROC consumed to exact EOF. The file
  uses MPPC-compressed record lists after two exporter control segments. The
  first, middle and last entries in each of Walker's catalogue tables were
  decoded, and each decoded ID matched the six-byte compressed-list index
  (688 sampled records).
- **v585:** all 437 fixed list blocks plus TALK_PROC consumed to exact EOF.
  This is also MPPC, but its exporter control payload differs from v402. Walker
  decodes only the catalogue tables whose field layouts were checked against
  this raw file; the remaining lists are skipped using their compressed index
  sizes and payload lengths, not guessed record strides. The key-table sample
  verifies the decoded IDs in the 18 selected catalogue tables (54 sampled records). This
  is a verified Walker catalogue subset, not a claim that the entire v585
  DataTranslator schema is bundled.

The newly supplied **v10 raw binary** is now verified end to end. Its 119
count-prefixed sections, including the variable `TALK_PROC` section, consume
the file to exact EOF (18,385,362 bytes). The walk contains 3,325 `TALK_PROC`
entries, 13 `SKILLTOME_SUB_TYPE` rows (68-byte records) after the Special20
block, and 2 `NPC_WAR_TOWERBUILD_SERVICE` rows (148-byte records) after the
Special100 block. The selected catalogue tables produce 1,544 weapons, 1,124
armor pieces, 163 fashion items, 117 face textures, 78 face shapes, 138 hair
entries, 247 flight entries and 45 mounts; the class table contains IDs 0–7.
The v10 diagnostic's catalogue counts are therefore backed by a raw-file walk,
not just a synthetic schema fixture. The raw file SHA-256 is
`25cb1e09e5518012eac6c7aa635d963dad6348ff9b0d6ab0736cc615c6f938f7`.

The older v12 and v70 raw binaries also pass full walks to exact EOF. They
contain the same two serialized arrays after special blocks: 68-byte
`SKILLTOME_SUB_TYPE` rows and 148-byte `NPC_WAR_TOWERBUILD_SERVICE` rows.
v70 has two structural candidates for the same numeric revision; the names-only
candidate has no explicit field mappings, so the parser selects the field-rich
candidate and continues to reject disagreements between equally informative
candidates. v159 remains a previously verified complete catalogue.
The newly supplied raw files have now been walked directly, not merely
fingerprinted. The v13, v85 and v127 CountOnly layouts are each revision-
specific (119, 169 and 197 tables); all three files consume exactly to EOF,
including their special blocks and variable TALK_PROC sections. The fresh
v268 file also passes its dedicated SizedLists layout: all 337 blocks and its
TALK_PROC section consume exactly to EOF. Its TALK_PROC begins at byte
89,761,802 and ends at byte 93,089,502; there are no trailing bytes.

The uploaded v340 file has no bundled table-field schema, but its self-
describing SizedLists framing is now independently verified. After the
994,547-byte initial header payload, the file contains 382 unique list blocks
with IDs 1..383 (only ID 59 is absent), 95,912 rows and 3 empty lists. Two
interleaved exporter controls are handled: 0xAB7689DD with a 15-byte payload
and trailing timestamp, and 0xEE35679F with an 81-byte payload. The terminal
TALK_PROC contains 3,411 entries and consumes the final 3,325,560 bytes to
exact EOF (103,555,171 bytes total). Table IDs, row counts and strides are
now observed from the stream itself; no field offsets have been inferred.

The uploaded v531 file's MPPC directory framing is also independently verified.
After the 1,237,473-byte header payload and two exporter controls
(0xAB7689DD: 15 bytes plus timestamp; 0xEE35679F: 80 bytes), Walker's
self-describing directory walk finds 419 list blocks, 106,113 indexed rows,
7 empty lists and 16,550,914 packed payload bytes. For every list, the sum of
the six-byte index entries' packed sizes equals the list's declared payload
length. Its terminal TALK_PROC contains 3,422 entries and consumes the final
3,346,396 bytes to exact EOF (21,774,912 bytes total). The MPPC payloads are
not decompressed by this structural probe; table field layouts and catalogue
IDs remain unverified.

The v340 and v531 probes are deliberately separate from catalogue parsing.
They validate the actual self-describing list directory, recognized control
blocks, TALK_PROC structure and exact EOF, but never enable catalogue fields,
item masks, or character class IDs. Revisions without independently verified
field mappings remain reported as unsupported rather than guessed.

The v340 IDs were also compared against v268's measured marker-to-table-index
relationship (v268 marker = table index + 1). On that conditional comparison,
only 74 of the 336 overlapping IDs retain the same record stride; 262 differ,
and v340 adds 46 IDs beyond the v268 range. Equal stride is not proof of equal
field meanings, but this mismatch demonstrates that copying v268 record
offsets into v340 would be unsafe. v531's 419 MPPC blocks also differ from
v402's 403 and v585's 437; its index/payload stream is checked independently
rather than borrowing another revision's table ordering.


### Additional raw files supplied for direct validation

The six uploads were checked against their actual little-endian header words,
SHA-256 digests and raw structure. v13/v85/v127/v268 are complete table walks
to exact EOF. v340/v531 are complete self-describing directory/TALK_PROC walks
to exact EOF, without claiming catalogue field validation.

| Header revision | Bytes | SHA-256 | Available schema / framing |
|---:|---:|---|---|
| v13 (0x3000000d) | 20,469,000 | 3bbfe401ac3b362d3771cb6fadd427207c59a026b9f39e0853e4ed1f5acfea99 | CountOnly, 119 tables; exact EOF |
| v85 (0x30000055) | 40,052,722 | 800de7fce3361cd9f10523e0d39f9a33c4500bed60b3d2671cadeff85f901399 | CountOnly, 169 tables; exact EOF |
| v127 (0x3000007f) | 48,765,563 | 030bf3dc462e05c3100609977fecbed1e360c76ef5aa64200792b8635f10e6b3 | CountOnly, 197 tables; exact EOF |
| v268 (0x3000010c) | 93,089,502 | 968da6f89938908b3dc509883e339821afd4fb77c0b8aa462a8919e181d329d2 | SizedLists, 337 tables; exact EOF |
| v340 (0x30000154) | 103,555,171 | d4a78c1eb0833fb4b81345f99150a38e018411f7e694c36930da060bf2181efa | 382 self-describing SizedLists blocks; exact EOF; fields unknown |
| v531 (0x30000213) | 21,774,912 | 25373fdf90f8098d6f3ee6b42fc1277e9fb6673511da76c3c3db1a536f4e3388 | 419 MPPC directory blocks; exact EOF; rows not decompressed |

The v13/v85/v127 layouts are not interchangeable despite sharing the older
count-prefixed framing. Their own table ordering, record sizes, special blocks
and TALK_PROC positions are selected by each revision's schema. For v340 and
v531, the complete list-directory stream is now verified, but the underlying
field schemas and decoded row values remain deliberately unavailable.

### Walker catalogue results from the 12-client diagnostics

These are the records actually exposed by Walker's Character Designer in the supplied diagnostic corpus. They compare catalogue growth but do not replace raw-binary validation of table layouts. The executable identities are mostly unverified; the `elements.data` revision is the reliable data label.

| `elements.data` | Weapons | Armor | Fashion | Face textures | Face shapes | Hair | Flights | Mounts | Class IDs read |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| v10 | 1,544 | 1,124 | 163 | 117 | 78 | 138 | 247 | 45 | 0–7 |
| v12 | 1,622 | 1,292 | 207 | 117 | 78 | 138 | 297 | 50 | 0–7 |
| v13 | 1,622 | 1,292 | 207 | 117 | 78 | 138 | 297 | 50 | 0–7 |
| v70 | 2,321 | 2,160 | 1,958 | 358 | 78 | 340 | 574 | 108 | 0–9 |
| v85 | 2,327 | 2,196 | 2,074 | 364 | 78 | 348 | 624 | 111 | 0–9 |
| v127 | 2,611 | 2,509 | 2,474 | 426 | 157 | 402 | 1,010 | 132 | 0–11 |
| v159 | 2,742 | 2,532 | 2,714 | 458 | 157 | 435 | 1,114 | 175 | 0–11 |
| v268 | 2,888 | 2,661 | 3,473 | 573 | 157 | 567 | 1,400 | 268 | 0–13 |
| v340 | — | — | — | — | — | — | — | — | no readable class table |
| v402 | 3,028 | 2,723 | 4,056 | 687 | 157 | 685 | 1,923 | 381 | 0–14 |
| v531 | — | — | — | — | — | — | — | — | no readable class table |
| v585 | 3,114 | 2,812 | 4,338 | 789 | 162 | 773 | 1,989 | 397 | 0–16 |

A dash means that the Character Designer could not extract a catalogue for that revision, not that the client contains zero such assets. v340 and v531 have no bundled Walker schema; their model diagnostics independently confirm that the 22 mapped legacy body combinations can still spawn. Class IDs above 11 are catalogue metadata only and do not establish working player rigs.

### Package revisions

All three container revisions the client dispatches on are read:

| revision | trailer | entry record | seen in |
|---|---|---|---|
| `0x00020001` | 272 B | 276 B | older packs |
| `0x00020002` | 272 B | 276 B | 1.3.6, 1.4.4, 1.5.2 packs; 2016 `trees.pck` |
| `0x00020003` | 280 B **or 272 B** | 288 B, 64-bit `dwOffset` | 1.5.2 `models.pck`; **1.8.4 `trees.pck`** |

`0x00020003` was refused outright before this work (`unsupported PCK version
00020003`). Verified end to end: `gfx.pck` from 1.3.6 parses to 3499 entries and
**all 3499** decode to the length their record claims.

**The version word does not identify a trailer layout.** Measured on the shipped
`trees.pck` files, whose trailer bytes are recorded verbatim in `src/pck.rs` as
`TREES_184_TRAILER`, `TREES_152_TRAILER` and `TREES_2016_TRAILER` and asserted by
three tests:

| file | version word | trailer | `dwEntryOffset` | word at `+12` | entries |
|---|---|---|---|---|---|
| 1.8.4 `trees.pck` | `0x00020003` | **280 B** | at `+8`, **32-bit** | `0xffffffff` | 326 |
| 1.5.2 `trees.pck` | `0x00020002` | 272 B | at `+8`, 32-bit | `0x00000000` | 325 |
| 2016 `trees.pck` | `0x00020002` | 272 B | at `+8`, 32-bit | `0x65676e41` (`Ange`) | 326 |

Two consequences, both encoded in the reader:

1. **A version-keyed table cannot be complete.** `0x00020003` names the 280-byte
   struct in `models.pck` and a narrowed 32-bit `dwEntryOffset` inside the same
   280-byte struct in `trees.pck`. The reader therefore *probes*: the version's
   own layout first, then `TRAILER_PROBES`, and accepts a candidate only when
   its guards, description tag and a full walk of the entry table to `count`
   all pass.
2. **The word at `+12` is not reliably `dwFlags`.** 1.5.2 wrote a real zero flag
   word there; the 2016 client wrote the ASCII start of its description
   (`Ange`), on the *same revision word*. The reader reads that field but lets
   the entry table decide: a package whose table walks cleanly opens whether or
   not bit 31 is set, and the flag is only named when the walk fails. Reading
   `trees.pck`'s `+12` as flags finds `0xffffffff` — an "encrypted" package that
   in fact decodes perfectly.

The narrowed 32-bit `dwEntryOffset` is legitimate rather than a misread: a
package that a 32-bit field describes cannot exceed 4 GiB, and this one is
26 MB.

### Two containers, told apart by the guard pair

A `.pck` is not always this package. `configs.pck` and `shaders.pck` ship in a
second Angelica container that shares the 12-byte prefix
(`0x4dca23ef`, size, `0x56a089b7`) and the 280-byte trailer, but differs in two
ways that matter to a reader:

| | retail v2 (guard `0xfdfdfeee`/`0xf00dbeef`) | Angelica (guard `0xa508bdc4`/`0x853567c8`) |
|---|---|---|
| directory | a forward table at `dwEntryOffset ^ 0xa8937462` | a run of zlib records walked *backwards* from the trailer |
| record | length-prefixed, masked, optional zlib | 8-byte prefix then a zlib stream of one 276-byte record |

The guard pair is therefore not a spare key: reading `dwEntryOffset ^ MASK` on
the `0xa508bdc4` pair gives an offset **past EOF** on both packs staged here
(`script.pck` `0x8950c58f` vs 44 330 bytes; `shaders.pck` `0x892d59dd` vs
8 225 973 bytes), while on the `0xfdfdfeee` pair it lands inside the file. Each
reader keeps to its own container; teaching `src/pck.rs` to accept both guard
pairs would have it seek past the end of the config packs.

Measured, in every case all entries decoding to their declared length:

| pack | container | entries |
|---|---|---|
| `gfx.pck` (1.3.1) | retail v2 | 3765 |
| `gfx.pck` (1.3.6) | retail v2 | 3499 |
| `configs.pck` (1.4.4) | retail v2 | 92 |
| `configs.pck` (older, 1.69 MB) | retail v2 | 106 |
| `shaders.pck` (8.23 MB) | Angelica | 371 |
| `script.pck` (1.5.2) | Angelica | 2 |

The 1.5.2 `script.pck` is the only staged archive carrying a version marker at
all: its two entries are a zero-length `dir` and a bare `version.sw` holding
`0.525.0`. Both are now reported, so a client card reads
`script.pck  Angelica pack v0x20002 · 2 entries · version.sw 0.525.0`. The
lookup matches the bare name as well as the `<stem>\version.sw` a patcher
writes, because this one uses the bare spelling.

## Package inventory

Fifteen staged packages, every entry decoded and checked against the length its
record declares — 12 806 entries, 0 failures:

| pack | container | entries | bytes out |
|---|---|---|---|
| `gfx.pck` (1.3.1) | retail v2 | 3765 | 51 972 120 |
| `gfx.pck` (1.3.6) | retail v2 | 3499 | 46 496 028 |
| `surfaces.pck` | retail v2 | 2285 | 127 318 710 |
| `interfaces.pck` | retail v2 | 1158 | 7 536 348 |
| `trees.pck` | retail v2 | 325 | 48 643 974 |
| `shaders.pck` | Angelica | 371 | 15 865 920 |
| `configs.pck` (older) | retail v2 | 106 | 11 347 918 |
| `grasses.pck` | Angelica | 103 | 4 014 681 |
| `configs.pck` (1.4.4) | retail v2 | 92 | 6 909 162 |
| `configs.pck` (1.3.6) | retail v2 | 66 | 3 160 870 |
| `configs.pck` (1.5.2) | retail v2 | 58 | 2 179 038 |
| `script.pck` (small) | retail v2 | 32 | 51 717 |
| `textures.pck` | retail v2 | 942 | — |
| `fonts.pck` | retail v2 | 2 | 8 242 268 |
| `script.pck` (1.5.2) | Angelica | 2 | 9 |

Note `grasses.pck` is in the Angelica container while `trees.pck` beside it is a
retail v2 pack — the container is a property of the pack, not of the client
version or the content type.

## Reading the files inside

A directory that parses proves nothing about its members, so the `content` mode
runs the owning reader over each one. Over the same corpus: **9 190 members
read, 3 failed**.

| extension | count | check |
|---|---|---|
| `gfx` | 3944 | `gfx_file::parse` after a GBK decode |
| `spt` | 100 | `__IdvSpt_0` magic at offset 8 (no parser: SpeedTree source) |
| `bon`, `ski` | 148 | length; containers with no leaf parser here |
| `sdr` | 60 | shader text |
| `mox` | 44 | `MOXBFRAME:` magic — **no reader in this project** |
| `dds`,`tga`,`bmp`,`jpg` | 4891 | magic and header, not pixels |
| `ttf` | 2 | sfnt magic (`00 01 00 00`), not glyphs |

Images are checked by header rather than by pixel: the offline toolchain has
only a stub `image`, but DDS carries a magic and a 124-byte header, TGA a type
field, BMP and JPEG their own magics, which is enough to catch truncation.

| extension | count | result |
|---|---|---|
| `dds` | 3604 | 3603 valid; **1 is machine code** (below) |
| `tga` | 856 | all valid |
| `bmp` | 404 | all valid |
| `jpg` | 27 | all valid |

Three members across the corpus are named exceptions rather than reader faults,
and are excluded from the exit status:

- `gfx/人物/技能/羽芒/翼击击中.gfx` in **both** `gfx.pck` builds — four bytes,
  `MOXT`.
- `interfaces/iconlist_guild.dds` — 5 MB of x86 machine code (`8b 44 24 04`,
  `c2 04 00` thunks) with long runs of `$` and three embedded `DDS ` strings
  whose header sizes are nonsense. Every 64 KiB window stays under 7.5 bits/byte
  and 42.6% is printable-or-zero. The pack's 1158 spans have **zero overlaps**
  and this member sits exactly where the byte stream places it, so it is the
  archive's content, not a misread offset.

What this still does *not* cover: none of these payloads are decoded to pixels
offline. `.xls`, `.lua`, `.txt`, `.ini`, `.dtf`/`.stf`/`.htf` (interface
descriptors), `.sgc`/`.scc` (script) and the remaining extensions are opaque
blobs to this project and are counted in the inventory only.

Robustness over the four largest packs (mutation of the trailer and record run,
never the payload): 1 000 rounds, 130 accepted, 870 refused, **0 panics**.

## Scenery

Six `.ecwld` files parse, from small instance maps to full world maps:

| file | blocks | grid | block | tree types | trees | water | grass | ornaments | effects | critters | sounds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `world` (2,848,200 B) | 22528 | 176×128 | 64 | 59 | 3649 | 9047 | 39116 | 41646 | 3542 | 1347 | 1044 |
| `world` (2.45 MB) | 22528 | 176×128 | 64 | 59 | 3938 | 9204 | 34896 | 26647 | 2275 | 1347 | 827 |
| `a37` (Morai, 1.4.4) | 4608 | 48×96 | 64 | 0 | 0 | 148 | 2704 | 8441 | 362 | 0 | 0 |
| `a70` | 2304 | 48×48 | 64 | 0 | 0 | 0 | 0 | 2853 | 1908 | 0 | 0 |
| `b01` | 256 | 16×16 | 64 | 0 | 0 | 0 | 0 | 605 | 205 | 0 | 0 |
| `a07` (1.5.2) | 256 | 16×16 | 64 | 0 | 0 | 26 | 0 | 202 | 22 | 0 | 0 |

The 2,848,200 B `world` is the original file. The checked-in fixture is
2,775,856 B after dropping all but four water-reference occurrences; its
non-water block payloads and both type tables are preserved.

`trees = 0` on the maps where `tree types = 0` is not a parser fault: those
clients place vegetation as **ornaments**, and a map with no tree-type table
cannot carry tree instances. The two world maps, which do carry 59 tree types,
report thousands of trees — the tree path is exercised.

## Trees

`count_trees` in `src/main.rs` is not version-dependent: it sums
`world_scene.blocks[*].trees.len()`, and `scene::Scene::parse` reads the tree
table from the same fixed header layout for every ECWLD version it accepts
(`version >= 12`, one layout). Trees are authored per block, so two maps of the
same client can differ by thousands while the reader behaves identically.

### Every point at which trees can be dropped, traced

`count_trees` (`src/main.rs`) sums `blocks[*].trees.len()` and never consults a
version. The placements are authored data, read by `scene::Scene::parse` from one
fixed block layout for every accepted version. So a tree can only disappear at
one of the places below, and each of them is reached *after* a map has authored
its trees:

| where | condition | effect |
|---|---|---|
| `trees::Trees::open` | `scene.tree_types.is_empty()` | returns no types, **no reason** — correct for `a91`/`a64`, which truly author none |
| `trees::Trees::open` | cache directory missing | `off_reason`: "no SpeedTree cache at …" |
| `trees::Trees::open` | `speedtreert.dll` unopenable | `off_reason` naming the DLL path and the OS error |
| `trees::Trees::open` | `trees.pck` unopenable | `off_reason` naming the pack path and the OS error |
| `trees::Trees::open` | `count == 0` with types authored | `off_reason`: "none of the N tree names … were found; first is …" |
| `main.rs` | any tree type failed | hard error, not a silent drop |

Note what is *not* in that list: no branch compares a version number. The
version split the brief asked about does not exist in the reader.

The five `off_reason` sites are all *visible*: each prints to stderr and is
carried on the `Trees` value so the UI can show it. A user-visible reason is the
difference between "trees do not spawn" and "trees do not spawn, and here is
why" — and in the shipped clients the reason being printed was the one that
mattered: the cache was never built, because source preparation aborted first.

### Correction: what the separator bug actually was

The first version of this section said `tree_source.rs` "indexed `trees.pck` with
raw backslashes". **That was half wrong**, and checking it changed the story:

* `pck::directory` **already folds backslashes.** It decodes each record's
  `szFileName[260]` through GBK and then does `decoded.replace('\\', "/")` before
  building the `Entry`. So the pack side never produced a backslash.
* The `.ecwld` tree table **also stores backslashes** — all 59 of the 1.8.4
  world's names do, measured from the file.

So both sides were backslashed, and the reader folded exactly one of them. The
old lookup lower-cased the world's name and compared it with the pack's
already-folded name, and the two never met:

| side | as stored | as the old code compared it |
|---|---|---|
| `trees.pck` (via `pck::directory`) | `trees\精简树木\雪松\x.spt` | `trees/精简树木/雪松/x.spt` |
| `world.ecwld` tree table | `Trees\精简树木\雪松\x.spt` | `trees\精简树木\雪松\x.spt` |

The fix is the same rule as before — fold on both sides — but the *diagnosis* is
that the reader was inconsistent with itself, not that the pack was unnormalised.
`the_pack_returns_forward_slashes_while_the_world_stores_backslashes` asserts all
four facts above from real bytes: the pack has no backslash, the world is all
backslashes, the old lower-case key misses, and the shared rule makes them meet.

### The lookup that stopped every tree from being baked

Trees do not fail in the reader; they fail in the *source preparation* that
happens before the SpeedTree bridge runs, and the defect there was measured
rather than assumed.

`src/tree_source.rs` built its index of `trees.pck` with `name.to_lowercase()`
and looked the scene's names up the same way. But every shipped `trees.pck`
stores **backslash** paths and every `.ecwld` writes **forward slashes**:

| pack | entries | names with `\` | names with `/` |
|---|---|---|---|
| 1.8.4 `trees.pck` | 326 | 326 | 0 |
| 1.5.2 `trees.pck` | 325 | 325 | 0 |

The pack holds `trees\精简树木\雪松\snowpinewithsnow1.spt`; the map asks for
`Trees/精简树木/雪松/SnowPineWithSnow1.spt`. Lower-casing leaves the separator
alone, so `contains_key` was **false for every asset in every client**, and
`extract_for_scene` returned `tree source asset missing` before writing a single
file. With no baked cache there was nothing for the bridge to load, so no trees
were placed — in 1.4.2, in 1.8.4, and in every version in between.

The runtime loader (`src/trees.rs`) already normalised correctly
(`normalise_tree_name`, `\` → `/` then lower-case); only the extraction path did
not. The rule now lives once, in `scene::normalise_tree_name`, and both readers
call it. Three tests in `src/scene.rs` pin it, using the real spellings from the
two shipped packs rather than names chosen to suit the code, and one of them
asserts the *old* lower-case-only behaviour does **not** match — so the bug
cannot come back silently.

`a91` and `a64` genuinely have zero trees: both declare zero tree types and zero
placements in their own ECWLD, which is authored content, not a read failure
(see *Instance maps*).

## Water

Water is a two-level structure: `maps/<id>/<id>.ecbsd` (or `world.ecbsd` for
the main world) is a manifest of `BSData/*.dat` paths plus a per-reference
record index. The referenced patch files are resolved relative to that map
folder, and decoded areas live inside those `.dat` records.

| map | water refs | unique refs | areas |
|---|---|---|---|
| `a07` (1.5.2) | 26 | 1 | 1 |
| `a37` (1.4.4) | 148 | 3 | 3 |
| `world` (1.8.4 CI fixture) | 4 | 4 | 4 (6,144 cells; 1,549 wet) |

Refs collapse to unique `(export_id, offset)` pairs before loading, which is why
148 refs become 3 areas rather than 148. The original, untrimmed 1.8.4
`world.ecwld` has 9,047 per-block water references and 111 unique pairs; the CI
fixture keeps one occurrence of four selected pairs and reports that narrower
scope explicitly.

An empty `bsdata` record is 16 bytes — `MOXB`, version 2, one entry, offset 0 —
which is an authored-empty record rather than a truncated one. Several of the
18 `a37` records are exactly that.

### Every water reference, bucketed

`water-record-survey --classify` puts every reference in its input corpus into
exactly one bucket and fails if the buckets do not add up. For the checked-in
1.8.4 subset, the four selected references all resolve and decode:

```
tools/offline_harness.sh water-record-survey --classify <element/maps>
```

| map | refs | unique | areas | empty record | unknown version | unknown format | read OK |
|---|---|---|---|---|---|---|---|
| `a07` (1.5.2) | 26 | 1 | 1 | 0 | 0 | 0 | 26 |
| `a37` (1.4.4) | 148 | 3 | 3 | 0 | 0 | 0 | 148 |
| `world` (1.8.4 CI fixture) | 4 | 4 | 4 | 0 | 0 | 0 | 4 |

The full-world 9,047-reference census is not a claim that all 111 unique
records were decoded by CI: only four water references and their four patch
files are staged in this fixture.

### 1.8.4, the real loader measured end to end

The committed fixture keeps the original 1.8.4 header, 22,528-block grid,
non-water block payloads and both type tables, while retaining one occurrence
of four selected water references. Its verbatim `world.ecbsd` is 2,678,024 bytes
and names 88 BSData paths; the four referenced patch files are staged beside the
world file under `maps/world/BSData/`. The test calls `Scene::load` and then the
same `water::load` path the viewer uses, so it covers the world → manifest →
patch path rather than only calling the record parser.

| patch record | revision | grid | wet cells |
|---|---|---|---:|
| `4.dat` record 1 | `4` | 32×32 | 17 |
| `7.dat` record 0 | `4` | 32×32 | 533 |
| `21.dat` record 0 | `0x10003000` | 60×64 | 900 |
| `44.dat` record 9 | `4` | 8×32 | 99 |
| **CI result** | **4 areas** | **6,144 cells** | **1,549** |

The fixture is a representative loader check, not a census of the 111 unique
water references in the original world. It proves that the viewer's world
folder is the right base for both `world.ecbsd` and the manifest's `BSData/...`
paths, and that both the plain v4 word and `0x10003000` decode through the real
loader.

The parser also distinguishes a compressed record's stored-length word from a
water revision: `0x1af` is 431, not an `A3DWaterArea` version. A record that
inflates but contains no water area is reported as such rather than being
mislabelled as an unsupported version.

## Known gaps, stated plainly

- **1.5.2 `gfx.pck` (256 MB) is not in the corpus.** Upload/download caps make it
  unreachable, so the GFX survey covers 1.3.1 and 1.3.6 only. Those two carry
  GFX versions 28–58 between them and all of them parse.
- **Encrypted packages are refused, not read.** The client supports them behind
  a flag; no retail pack in the corpus sets it, so the refusal is honest rather
  than guessed.
- **Split packages are named, not followed.** A `.pck` whose prefix declares
  more bytes than the file holds is reported as `split package … the rest is in
  <stem>.pkx`. Reading across the split is not implemented.
- **`elementclient.exe` version resources** identify 1.4.2 exactly. The 1.5.2
  binary has no `RT_VERSION` resource at all, so it is reported as an unverified
  build with its hash rather than assigned a version.
- **Interface limits are not versions.** Elements-data revisions not
  represented by a bundled schema remain named and their catalog-dependent
  sections stop; `tasks.data` beyond its separately supported header remains
  unparsed. That is a viewer limitation, not evidence that the client file is
  unreadable.

## Map matrix (`matrix-maps`, 18 November 2026)

One line per map per client, produced by `tools/offline_harness.sh matrix-maps
<clients dir>` with the same readers the viewer uses. A map that fails prints its
error and the mode exits non-zero.

| client | map | blocks | grid | tree types | trees | water refs | grass | ornaments | effects | models | sounds | precinct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.8.4 | `a37` | 4608 | 48x96 | 0 | 0 | 148 | 2704 | 8441 | 362 | 0 | 0 | 29 zones |
| 1.8.4 | `world` | 22528 | 176x128 | 59 | 3649 | 9047 | 39116 | 41646 | 3542 | 95 | 1044 | 383 zones |

The `world` row counts the original untrimmed file; the committed CI fixture
preserves its non-water world data but filters the water list to four selected
references. Its JSON therefore reports four water references, not 9,047.

`a37`'s 148 water references are the number the water classifier is required to
account for, and they are all read: 3 areas, 18 shoreline waves, 3,146 points.

`a37` shows **29 zones**, not 383: 383 is the *world* map's count. What makes
that more than an assertion is that the 383-zone file exists separately
(885,012 B) and does **not** belong to `a37`: put it in a37's folder and
`matrix-maps` reads `383 zones, 240 OUTSIDE the map`, while in `world`'s folder
it reads `383 zones` with nothing outside. Both modes catch the mix-up —
`instance` prints an `outside` column, and `matrix-maps` appends
`N OUTSIDE the map` to the precinct cell when any anchored zone centre falls
outside the map's own centred extent.

The file this checkout stages, `google_drive/precinct.clt` (78,858 B), is a
**third** thing: byte-identical to the one beside both `world` and `a37` in the
staged 1.8.4 client, and 29 zones with **no stereo ambience at all**. The
numbers quoted for "the 1.8.4 precinct" — 383 zones, 783 tracks, 347 zones with
a day ambience path, 345 with a night one, from 43 distinct day files and 43
distinct night files — are the 885 KB world file's. Both are measured, side by
side, by `tools/offline_harness.sh precinct`:

```
file                                                  ver  zones  tracks     day   night  paths      bad
google_drive/precinct.clt                               7     29      29       0       0      0        0
/tmp/cl1element/maps/a37/precinct.clt                   7    383     783     347     345     60        0
```

An earlier version of this paragraph said the file had been "copied into" a37's
folder from the world map's own directory. That was wrong about the mechanism
and right about the symptom: the directory holding the 383-zone file is named
`a37` too, and the two clients' `a37` folders differ in exactly this one member.
The extent test is what settles which map a precinct describes, and it was
always the right test — the provenance story around it was the part that was
invented.

### Instance maps (`instance`, 18 November 2026)

`tools/offline_harness.sh instance <maps dir>` loads every instance folder the way
the viewer does and prints one row per map. For the 1.8.4 `a37`, whose own files
are staged:

```
map    ecwld    blocks    extent   zones centres tracks  outside  english names
a37    v          4608 6144x3072      29      29     29        0  Celestial Lake / Candlelight Village
```

Every one of the 29 zones has a centre, all 29 playlist tracks survive, the zone
names reach English, and **`outside` is 0**: every zone centre falls inside the
map's own centred extent. `extent` is the map's own `.trn2` header, which carries
no world transform — the frame is the centred one, proved by a37's own precinct
(see `Findings/Unsupported-client-paths.md`).

**A correction worth keeping.** An earlier version of this section reported
*383 zones, 783 tracks* for `a37` and cited `Upcoming / The Harshlands`. Those
are the **world** map's numbers: the file staged as `a37/precinct.clt` was
byte-identical to the one beside `world.ecwld`. Under that mix-up 240 of the 383
centres fell outside a37's extent, which is what exposed it — a whole-map
precinct beside an instance map does not fit, and the `outside` column now says
so instead of the row looking healthy.

### GFX container versions in one pack (18 November 2026)

`MOXTVersion` as authored in the staged 1.3.1 `gfx.pck`. Counted with the pack's
own directory, so this is the archive's own content, not an inference:

| version | roots | | version | roots |
|---|---|---|---|---|
| 28 | 25 | | 35 | 181 |
| 29 | 6 | | 37 | 648 |
| 30 | 219 | | 39 | 3 |
| 31 | 19 | | 40 | 16 |
| 32 | 170 | | 41 | 85 |
| 33 | 399 | | 45 | 10 |
| 34 | 93 | | | |

2,071 `.gfx` members; **1,874 carry a `MOXTVersion` header**, and the table sums
to 1,874. One member is an empty container (the four-byte `MOXT` stub, below);
the remaining 196 are members whose name ends `.gfx` but whose content is not a
versioned root. The newest version in this pack is **45**, which is why the
older "79 is the format ceiling" claim needed a different pack to test — 79 was
one measurement from the 1.4.2 pack, and the version history plus the reader's
version-gated keys handle the rest (`Findings/Gfx-version-ceiling-2026-11-18.md`).

The full element sweep over the same 2,071 roots: **2,070 parse, 0 reach
`Spec::Unknown`**, and the single failure is the empty `MOXT` stub — so no
element id in this corpus is unhandled. Elements, and the number of roots that
carry at least one of each id:

| id | what | elements | roots |
|---|---|---|---|
| 100 | decal | 1,285 | 426 |
| 101 | decal variant | 2,183 | 648 |
| 102 | decal variant | 46 | 17 |
| 110 | ribbon | 1,096 | 258 |
| 120 | particle | 680 | 345 |
| 121 | particle (box) | 252 | 140 |
| 122 | particle | 40 | 40 |
| 123 | particle | 2,786 | 1,257 |
| 124 | particle (cylinder) | 481 | 189 |
| 125 | particle (generation sequence) | 1 | 1 |
| 130 | light | 521 | 499 |
| 140 | cylinder | 786 | 225 |
| 150 | fractal | 315 | 69 |
| 151 | lightning | 11 | 7 |
| 160 | model | 210 | 108 |
| 170 | sound | 355 | 340 |
| 180 | wave | 40 | 13 |
| 190 | curve (paraboloid) | 136 | 34 |
| 200 | child root (nested `.gfx`) | 21 | 5 |

Element 123 is the most common type in the whole archive, in more than half the
roots — a pack where it did not draw would look almost empty. Element 170 is the
only id the player counts without performing it (`Findings/Unsupported-client-paths.md`).

## Item status (18 November 2026)

One line per numbered item, with what settled it. "static" means the claim was
read out of the source and traced by hand; "measured" means a number came from
running a reader over a file — in this session that means Python over a file
downloaded from Drive, not Rust. Numbers from CI log lines are marked *CI*.

**What CI confirmed, and what it did not.** Run `44706594863` on commit
`719c8a3` is green on both jobs: "Rust checks and tests (Linux)" and "Windows
executable (x64)". On the Linux job, step 18 *Run viewer unit tests* and step 19
*Check formatting* both report success, which is what makes the tests below
compiled and passing rather than merely written. **The log text itself is not
retrievable through this environment's API** (the log endpoint returns an empty
body), so no pass or skip *count* in this document is quoted from CI: the counts
here come from static reading, and the green/red verdict is from the job and step
conclusions, which are readable. A number that is not from static reading is
labelled *measured* and carries the file it was measured on.

**1.1 — PCK trailer layouts tested from independent fixtures: done.**
Three shipped trailers are now recorded as literal hex — `TREES_184_TRAILER`
(280 B), `TREES_152_TRAILER` (272 B), `TREES_2016_TRAILER` (272 B) — and the tests
assert against those bytes, not against `TRAILER_PROBES`/`REVISIONS`. The
previous test rebuilt its fixture from the probe table, which only proved the
table agreed with itself. *(measured: bytes extracted from the shipped packs;
verified byte-identical to the files before being written into `src/pck.rs`.)*

**1.2 — Drive byte-check of the `trees.pck` trailers: done for 1.8.4, 1.5.2 and
2016; blocked for `litmodels.pck`.** All three trailer structures decode and are
pinned by tests. `litmodels.pck` is **not** checked because every copy on Drive
is 279 MB–2 GB, past the 100 MiB limit of the only file-transfer path this
session has, and CI has no Drive access at all — see `B-33` in
`docs/blockers.md` for the exact measurement that would settle it. *(measured:
1.8.4 `0x00020003`/280 B/326 entries/table 26,203,745; 1.5.2 `0x00020002`/272 B/325
entries/table 20,159,620; 2016 `0x00020002`/272 B/326 entries/table 25,430,518.)*

**1.3 — Trees, answered statically: done, and it found a real defect.**
(a) `count_trees` is **not** version-dependent — it sums
`blocks[*].trees.len()` from one fixed block layout. (b) Every drop point is
traced in *Every point at which trees can be dropped* above; five live in
`trees::Trees::open` and each carries a visible reason. (c) `a91` and `a64` truly
declare zero tree types and zero placements. (d) Verdict: **the trees did not
spawn because `src/tree_source.rs` lower-cased `trees.pck` names without folding
the path separator, so every lookup missed** (326/326 pack names use `\`, every
ECWLD uses `/`). Fixed by moving the one correct rule to
`scene::normalise_tree_name` and calling it from both readers; three tests in
`src/scene.rs` pin it using the real spellings. *(measured: 326/326 and 325/325
names carry backslashes; static: the lookup trace.)*

**1.4 — The four rejected GFX files: named, not dropped.**
`zero_flag` now reports the field **and the value it carried** instead of a bare
"unsupported", so the effect is never silently lost. `SurfaceUseParentDir` is the
one of these that shipped clients actually set — 16 elements in 8 roots, all
skill effects — while `keyNumber` and `GridAnimationLines` appear **zero** times
in the staged corpus; `StopEmitWhenFade` has no SDK documentation, so it is
recorded and not guessed. No version number was added for any of them. *(measured
from the corpus census in `Findings/World-effects-2026-11-09.md`; MOXTVersion for
the affected roots is 33–37, unchanged.)*

**2.1 — water versions: covered, including 1.8.4's own word.** `WATER_VERSIONS`
holds both `0x100SSSSS` words, and the reader also accepts the plain revision `4`
used by several 1.8.4 BSData water records; the staged `21.dat` record 0 uses
`0x10003000`. Anything else is refused by name.
The v4 record keeps the v2/v3 field order, so it is one more row in the offset
table rather than a second reader: its header is four bytes instead of eight,
and its cell mask sits at version+120 on a 32x32 grid rather than at version+37
on a 1x1 one. *(Measured against `BSData/4.dat`, `7.dat`, `21.dat` and `44.dat`
from the 1.8.4 client: five of the seven examined records decode as grids;
`21.dat` records 15 and 25 carry other BSData data. The CI chain test now
exercises four decoded records through the real loader; see the Water section.)*

**2.2 — `gfx_light` keypoint count and interpolation: already covered.**
`MAX_KEYPOINTS` is 8, and `InterpolateMode` is refused unless `0` — measured at
11,844 of 11,844 keypoints in the staged corpus. *(measured.)*

**2.3 — DDS formats: already covered.** `DXT1`/`DXT3`/`DXT5` plus raw 32-bit BGRA
are read; `DX10`, cube and volume surfaces are refused **by name**, with a test
asserting `DX10` is rejected rather than mis-decoded. *(static + unit test.)*

**2.4 — lightmap 256×256: already covered.** Native masks are 256² with 128
accepted; only sources at or below 256 px are upscaled, so no 256 px mask is
resampled from a larger one. *(static.)*

**2.5 — `angelica_pck` versions, single table: already covered.** The
container's tag word is `0x56a089b7` in 1.5.2 and **zero** in 1.8.4 (measured on
both `configs.pck`), so it is checked as part of the family rather than as one
exact value — which is why one reader serves both. *(measured.)*

**2.6 — encrypted flag: changed from "refuse on the bit" to "the table decides".**
Measured: the 2016 client writes `0x65676e41` (`Ange`, the start of its
description) into the field that 1.5.2 fills with a real zero `dwFlags`, on the
**same** revision word. Refusing on bit 31 alone would therefore reject a package
that decodes perfectly. The reader now walks the table first and names the flag,
the revision and the bit only when the walk fails; two tests cover both halves.
*(measured on three shipped packs; asserted by
`a_flag_bit_does_not_refuse_a_package_whose_table_decodes` and
`an_unreadable_table_with_bit_31_set_is_refused_as_encrypted`.)*

**2.7 — grass limits: already covered.** The caps sit three orders of magnitude
above the measured maximum (the 1.8.4 world's 254 grass types) and refuse by
name rather than silently clamping. *(measured.)*

**2.8 — count caps: already covered.** `MAX_TREE_TYPES` = `MAX_GRASS_TYPES` =
4096 in `scene.rs`, `ENTRY_LIMIT` = 1,000,000 in `pck.rs`, each with a comment
naming the measurement it clears. *(measured.)*

**2.9 — legacy 59-type bridge on 1.8.4: done.** 1.8.4's world declares exactly
59 tree types, so it sits **on** the boundary and is servable by the legacy path,
where padding is a no-op. The `> 59` comparison now uses
`LEGACY_BRIDGE_TREE_TYPES` instead of a second literal, and four tests pin the
boundary, the refusal at 60, the padded size and the cache key. *(measured: 59
types in the 1.8.4 world; the tests run on the Windows job, where
`windows_setup` is compiled.)*

**2.10 — audio codecs: already covered.** The codec table is built from the
measured container tags; nothing new was added. *(static.)*

**2.11 — skipped tests say so and are counted: done.** Every corpus test that
cannot see its file prints `SKIPPED:` with the path, increments a counter, and
now also lands in the **job summary** with a passed/skipped table. `PWE_CORPUS=require`
turns a skip into a failure. *(static; the workflow change was checked against
realistic `cargo test` output locally before being committed.)*

**2.12 — `elements.data` family `0x3000`: already covered.** `ElementsHeader`
splits the word into family and version, tests the family across several
releases, and rejects a same-version word with a different family. *(static.)*

**2.13 — a failed map names the map and the error: already covered.** *(static.)*

**2.14 — `terrain_block` versions 2..=6: already covered.** *(static.)*

**2.15 — `music.rs` precinct non-numeric refusal: already covered.** *(static.)*

### What is not done, and exactly what would settle it

`litmodels.pck` is the only item above that is not closed. It is **B-33**: every
copy on Drive is larger than the 100 MiB the session can transfer, and CI has no
Drive access. The measurement that would settle it is one line — the 280 trailer
bytes and the declared count of 1.8.4's `litmodels.pck` — which requires either a
staged copy in the workspace or a CI job with the file present. Until then the
split-package reader (`B-9`) remains the claim that covers it, and that claim is
unit-tested against a synthetic split rather than against the shipped 2.86 GB
file.

The `pw-184` CI JSON uses the scoped fixture described above: it preserves the
original non-water payload but keeps four selected water references, not the
original world's full 9,047-reference census.

<!-- BEGIN GENERATED MATRIX -->
## Client x category, generated from the CI JSON

Every cell below is produced by `tools/matrix-from-ci.py` from the files on
the `ci-results` branch, which CI writes by running the shipped readers over
real client bytes. Nothing here is typed from memory, and no cell is left
blank.

| category | 1.3.1 | 1.3.6 | 1.4.2 | 1.4.4 | 1.5.2 | 1.8.4 | 2016 pack |
|---|---|---|---|---|---|---|---|
| world ECWLD | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | 22528 blocks, 176x128 grid, tree types 59 | blocked: no `ci-results/pw-2016.json` |
| terrain T2BK | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | blocked: not in the staged fixture | blocked: no `ci-results/pw-2016.json` |
| lightmaps T2LM | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | blocked: not in the staged fixture | blocked: no `ci-results/pw-2016.json` |
| water (BSData) | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | 4 areas, 6144 cells, 1549 of them wet | blocked: no `ci-results/pw-2016.json` |
| trees | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | 59 types, 3649 placements | blocked: no `ci-results/pw-2016.json` |
| GFX effects | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | blocked: not in the staged fixture | blocked: no `ci-results/pw-2016.json` |
| music precinct | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | 1 precinct.clt files | blocked: no `ci-results/pw-2016.json` |
| sounds | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | 1044 authored sound refs | blocked: no `ci-results/pw-2016.json` |
| zone names | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | the ECWLD carries no zone table; zone names are the precinct's (see the music precinct row) | blocked: no `ci-results/pw-2016.json` |
| instances | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | a64:0types/0trees/34grasstypes/1936grass a84:20types/417trees/57grasstypes/6720grass a91:0types/0trees/23grasstypes/13328grass | blocked: no `ci-results/pw-2016.json` |
| DDS textures | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | blocked: not in the staged fixture | blocked: no `ci-results/pw-2016.json` |
| package trailers (pck) | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | 1 packs, all directories read | blocked: no `ci-results/pw-2016.json` |
| package trailers (angelica) | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | blocked: not in the staged fixture | blocked: no `ci-results/pw-2016.json` |
| elements data | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | blocked: not in the staged fixture | blocked: no `ci-results/pw-2016.json` |
| tasks data | blocked: no `ci-results/pw-131.json` | blocked: no `ci-results/pw-136.json` | blocked: no `ci-results/pw-142.json` | blocked: no `ci-results/pw-144.json` | blocked: no `ci-results/pw-152.json` | blocked: not in the staged fixture | blocked: no `ci-results/pw-2016.json` |

8 cells measured ok, 0 named refusals, 97 blocked, 0 SILENT.

### Where these numbers come from

Measured (CI files): `ci-results/pw-184.json`.

### Blocked clients

These clients have no measurement, so every one of their cells is
`blocked` rather than guessed. Each needs the file named to close it:

- **1.3.1** (`ci-results/pw-131.json`): stage that client's files under `tests/fixtures/clients/pw-131/` and the measure step picks them up with no other change.
- **1.3.6** (`ci-results/pw-136.json`): stage that client's files under `tests/fixtures/clients/pw-136/` and the measure step picks them up with no other change.
- **1.4.2** (`ci-results/pw-142.json`): stage that client's files under `tests/fixtures/clients/pw-142/` and the measure step picks them up with no other change.
- **1.4.4** (`ci-results/pw-144.json`): stage that client's files under `tests/fixtures/clients/pw-144/` and the measure step picks them up with no other change.
- **1.5.2** (`ci-results/pw-152.json`): stage that client's files under `tests/fixtures/clients/pw-152/` and the measure step picks them up with no other change.
- **2016 pack** (`ci-results/pw-2016.json`): stage that client's files under `tests/fixtures/clients/pw-2016/` and the measure step picks them up with no other change.

The staging is the only thing missing. The readers themselves run on
whatever is staged, so a client with bytes gets a row the same run.

### Static facts, cited

Read out of the source, not measured, and labelled as such:

- `WORLD_VERSIONS` / `REVISIONS`: `src/pck.rs` (the container revision table and the byte offsets each revision uses).
- `WATER_VERSIONS [0x10002000, 0x10003000]` plus the plain revision `4`: `src/water.rs`, the area revisions the loader accepts; anything else is refused by name. Every one of the 160 zlib-framed water records in the 1.8.4 patches declares a length that fits inside its record and inflates to exactly that window with a real end marker, so `pck::inflate` is used unrelaxed.
- `terrain_block::KNOWN_VERSIONS 2..=6`: `src/terrain_block.rs`, the TRN2 header versions the reader accepts.
- Water and terrain refusals name the file since the change to `water::load`; before it, `water (BSData)` reported a bare errno.

<!-- END GENERATED MATRIX -->
## Status of every item, 1 to 4

One line per item, each labelled. `measured (CI file)` means the number comes
from a file on the `ci-results` branch, written by a reader over real client
bytes. `static (file:line)` means it was read out of the source. `blocked`
always names the measurement that would close it.

### 1. The tree problem

| item | status |
|---|---|
| 1.1 `pck::directory` returns `/` for a backslash name | **measured** (`tests/fixtures/trees-184/`, unit test `tree_source::tests::the_pack_returns_forward_slashes_while_the_world_stores_backslashes`). The earlier "the index kept backslashes" diagnosis is **wrong**: the fold at `src/pck.rs:1077` normalises entry names. The real asymmetry was that only one side was folded. |
| 1.2 `tree_source::extract_for_scene` end to end | **measured** (`tests/fixtures/trees-184/`): 59 types resolve to 59 `.spt` and 59 `.dds`, and `tree-placements.tsv` holds 1 header + **3649** rows. Runs in CI. |
| 1.3 every "Trees off" branch logs its reason | **measured (CI file)** for the branch that fired, **static** for the rest. `Trees off` reasons are in `src/trees.rs` (`no SpeedTree cache at …`, `cannot open …/speedtreert.dll`, `cannot open …/trees.pck`), each carried in `off_reason` to the UI. The cache key is `pwt09-{key}` from `src/windows_setup.rs`; the key includes the DLL hash, so a missing DLL or a stale cache names itself. |
| 1.4 placement counts compared against the parsed ECWLD | **measured (CI file)**: `ci-results/pw-184.json` `ecwldTreePlacements` = **3649**, identical to the 3649 rows 1.2 writes. Equal counts mean the reader is not at fault and the fault was after the parse — which is what the separator fold was. |
| 1.5 `a91` and `a64` author zero trees | **measured (CI file)**: `instances` = `a64:0types/0trees a84:20types/417trees a91:0types/0trees`. Both declare zero tree **types**, so zero placements is authored, not lost; they are excluded from the failure. |
| 1.6 one run log from a 1.4.2 or 1.5.2 client | **blocked — requested, not blocking.** Needs a run of a 1.4.2 or 1.5.2 client on the same map with stderr saved to a text file, plus a 1.8.4 run. It cannot be taken here because no client can be launched in this environment (no Wine, no GPU path) and only GitHub is reachable from it, so the client files cannot be downloaded either. It is in the PR description as a request. |

### 2. Silent-drop audit

| item | status |
|---|---|
| 2.1 every candidate site classified | **measured**: `tools/audit-silent-drops.py` reports `184 sites, {'probe': 61, 'unreachable': 118, 'named': 5}`, **zero Fix**. The list is `docs/silent-drops.md`, generated, with file, line and status. |
| 2.2 every Fix site fixed or counted | **measured**: the only genuine drop the audit found — `src/world_catalog.rs` losing malformed `instance.txt` lines — now calls `load_status::dropped(Category::Instances, …)` naming the line and the offending field. `water::load` also records an EC-BSD loss naming the file, and three `else { continue }` sites in the same function that discarded a whole water surface in silence now `diag!` with the patch, the BSData index and the number that did not fit. |
| 2.3 a test that fails on an empty-and-silent loader | **measured**: `src/load_status.rs::empty_tests` (4 tests) and `src/tree_source.rs::authored_placements_that_are_not_written_are_counted_as_a_loss`, which drives the real fixture. |

Two of these tests were wrong when first written and are worth naming, because
each was a test that could not fail:

- A guard wired into `src/main.rs` compared two numbers computed by the same
  expression, so it was a tautology. Removed rather than shipped; the real check
  compares parsed placements against rows actually written.
- `empty_and_silent_is_refused` asserted the string `silent-drop` appeared in a
  message that never contained it, and CI caught it. The message now says what to
  do instead, and the test asserts that.
- `Cell::silent` was never constructed, so "no SILENT cell" could never fail.
  It is now produced by a world that declares tree types but yields no
  placements, which is the reported symptom.

### 3. Compatibility matrix

| item | status |
|---|---|
| 3.1 six clients plus the 2016 pack | **blocked** for 1.3.1, 1.3.6, 1.4.2, 1.4.4, 1.5.2 and the 2016 pack: no `ci-results/<client>.json` exists, because only the 1.8.4 fixture is staged in the repository. Closing it needs those clients' world files, `trees.pck` and instance maps committed under `tests/fixtures/clients/<name>/` (each file under 100 MiB); the measure step then writes the JSON with no code change. **measured (CI file)** for 1.8.4. |
| 3.2 all fifteen categories | **measured (CI file)** for 1.8.4 and **blocked** for the rest, per category, in the generated table above. |
| 3.3 OK / NAMED-REFUSAL / SILENT | **measured (CI file)**: of the fifteen named categories, 8 ok, 0 named refusals, 0 SILENT; the JSON also carries a ninth `ok` for grass, which the task's category list does not name and the table above therefore omits. Several cells are `blocked: not in the staged fixture`, which is a property of a staged subset and not a claim about the client. |
| 3.4 written from the JSON, not from memory | **measured**: the generated block is produced by `tools/matrix-from-ci.py` from `ci-results/*.json`, and every cell carries one of the three labels. |

### 4. Standing open items

| item | status |
|---|---|
| 4.1 `WATER_VERSIONS` | **measured (`src/water.rs`)**: `[0x10002000, 0x10003000]` plus the plain revision `4` 1.8.4 writes. The `4` layout is byte-measured against the shipped `BSData/7.dat` record 0 (32x32 grid, 533 wet cells, 46 shoreline waves ending the record); the end-to-end CI fixture exercises both v4 and `0x10003000` records, while `0x10002000` is not represented in the staged 1.8.4 files. |
| 4.2 `gfx_light.rs:94-95` | **static (`src/gfx_light.rs`)**: still open, unchanged in this work. |
| 4.3 `gfx_decal.rs:346-385` | **static (`src/gfx_decal.rs`)**: `StopEmitWhenFade` and `keyNumber` are **not** added, because the Drive SDK does not document them and the task says to record rather than guess. |
| 4.4 DDS formats | **static (`src/model_dds.rs`)**: the formats accepted are the ones in that reader; the matrix samples 400 DDS entries per pack, so its row is a sample count, not a census. |
| 4.5 lightmap 256x256 | **static (`src/terrain_lightmaps.rs`)**: `tile_side` decides from the file; the 256 assumption is not asserted anywhere in the new path. |
| 4.6 `angelica_pck.rs:116` single revision table | **static (`src/angelica_pck.rs`)**: still one table. |
| 4.7 encrypted packages | **static (`src/pck.rs`)**: `ENCRYPTED_FLAG 0x8000_0000` is recognised and the entry is refused by name; no encrypted package is staged, so it is not measured. |
| 4.8 grass | **measured (CI file)**: the world authors 254 grass types and 39116 placements, `a84` 57/6720, `a91` 23/13328 and `a64` 34/1936, all from `ci-results/pw-184.json`. Note `a91` and `a64` author grass while authoring no trees at all, which is why a zero tree count there is authored and not lost. |
| 4.9 count caps | **static**: `ENTRY_LIMIT 1_000_000`, `MAX_TREE_TYPES 4096`, `MAX_GRASS_TYPES 4096`, `MAX_BSDATA_FILES 10_000`, `MAX_REASONS 512` in `src/load_status.rs`. |
| 4.10 audio codecs | **static**: unchanged in this work. |
| 4.11 drive-dependent tests report "skipped" and are counted | **static**: the harness modes report their skip; this environment cannot run them. |
| 4.12 element family `0x3000` | **static (`src/client_detect.rs`)**: `family()`; no `elements.data` is staged in the 1.8.4 fixture, so the cell is `blocked: not in the staged fixture`. |
| 4.13 terrain block `2..=6` | **static (`src/terrain_block.rs`)**: `KNOWN_VERSIONS`; no TRN2 file is staged, so `terrain T2BK` is blocked for every client. |
| 4.14 failed-map notice | **static**: unchanged in this work. |
| 4.15 `litmodels.pck` B-33 trailer-and-table fixture | **blocked**: the file cannot be downloaded from this environment (only GitHub is reachable), so the trailer-and-table slice cannot be staged. Closing it needs that slice committed under `tests/fixtures/`. |
