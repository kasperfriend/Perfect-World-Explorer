# Walker class and race compatibility

Walker must not infer that a class exists just because this Explorer
knows its name. The selected client's own model files are the source of truth:
Walker looks for that class/gender's body ECM and body SKI and only offers a
combination when those files are present. A readable `CHARRACTER_CLASS_CONFIG`
table is useful for item speeds and masks, but it is not required to discover a
body rig. Head SKI, face BON/SKI and per-character default INI files are
optional capabilities; missing files must not make an otherwise loadable body
unavailable.

## Known class IDs

These names and race associations describe the common modern roster. Regional
clients may localize or rename classes differently; ID 16 is called
**Blood Spirit** in some distributions and **Reaper** in others.

| Client class ID | Class | Race | Gender restriction |
|---:|---|---|---|
| 0 | Blademaster | Human | None |
| 1 | Wizard | Human | None |
| 2 | Psychic | Tideborn | None |
| 3 | Venomancer | Untamed | Female |
| 4 | Barbarian | Untamed | Male |
| 5 | Assassin | Tideborn | None |
| 6 | Archer | Winged Elf | None |
| 7 | Cleric | Winged Elf | None |
| 8 | Seeker | Earthguard | None |
| 9 | Mystic | Earthguard | None |
| 10 | Duskblade | Nightshade | None |
| 11 | Stormbringer | Nightshade | None |
| 12 | Technician | Human | Female |
| 13 | Edgerunner | Winged Elf | Male |
| 14 | Wildwalker | Untamed | Male |
| 15 | Bard | Tideborn | None |
| 16 | Blood Spirit / Reaper | Earthguard | None |
| 17 | Azure Dragon | Nightshade | None |

The code knows the names, races and gender rules for IDs 0-17. Runtime
availability for the legacy IDs 0-11 is driven by the selected client's actual
class-specific body ECM/SKI files and the known folder mapping, not by requiring
a class table or assuming every client has the full roster. The class table is
optional metadata for catalogue-dependent behavior. Unrecognised IDs are
retained as numeric IDs and reported without inventing a name or race.

## What Walker can assemble today

The 12 uploaded diagnostics cover clients labelled 1.3.1, 1.3.6, 1.3.9,
1.4.4, 1.4.8, 1.5.2, 1.5.5, 1.6.6, 1.7.2, 1.7.8, 1.8.0 and 1.8.4. The
executable fingerprints are mostly unverified, so these labels should be
understood as the diagnostic folder/build labels and data revisions, not as
independently authenticated executable versions.

- **Body-rig coverage:** the 22 supported legacy class/gender combinations
  (Venomancer female-only and Barbarian male-only) appear in stages. Each of
  the three 1.3.x clients has 10/22 body ECM/SKI combinations. The 1.4.4 and
  1.4.8 clients have 18/22. Starting with the 1.5.2 client, all 22 are present
  through the 1.8.4 client.
- **Class IDs 0-7:** the classic Blademaster, Wizard, Psychic, Venomancer,
  Barbarian, Assassin, Archer and Cleric body-folder mappings are present in
  the older clients in varying combinations and in all later reports. Psychic
  and Assassin male/female body pairs are absent from all three 1.3.x reports
  and present from the 1.4.4 report onward. Walker offers only combinations
  whose body ECM and body SKI are actually present.
- **Class IDs 12-16:** the Walker maps these classes to their own client body
  folders: Technician `神机女`, Edgerunner `羽锋男`, Wildwalker `妖猴男`, Bard
  `琴剑男`/`琴剑女` and Blood Spirit `血灵男`/`血灵女`. Their body, head and
  face stems were read from the client files, not guessed: `神机女头.ski`,
  `羽锋男头.ski`, `妖猴男头N.ski`,   `琴剑男ex.ecm` with `琴剑男头N.ski` and
  `血灵女头N.ski`, with face stems `神机女标准脸`, `羽锋男标准脸`,
  `妖猴男标准脸`, `琴剑男标准脸`, `琴剑女标准脸`, `血灵男标准脸` and
  `血灵女标准脸`. Bard bodies are numbered like Psychic: `bodyID` 2 selects
  `琴剑男3.ski` and the numbered face package `琴剑男标准脸3.bon/ski`. Blood
  Spirit ships a single unnumbered body file (`血灵男.ski`, `血灵女.ski`) and
  keeps the first present body variant. Measured body presence: Technician and
  Edgerunner from the v268 client, Wildwalker from v340, Bard from v531 and
  Blood Spirit from v585.
  ID 17 (Azure Dragon) is absent from these class tables and has no verified
  body folder, so it is reported but not offered.
- **Class IDs 8-11:** Seeker and Mystic body rigs first appear in the 1.4.4
  report (and are present in 1.4.8). Duskblade and Stormbringer first appear
  in the 1.5.2 report. Their head skin is numbered like the classic 5-variant
  heads (`剑灵男头1.ski` through `剑灵男头5.ski`, `魅灵`, `夜影`, `月仙` alike),
  while their body skin is a single file. They ship no separate face BON/SKI,
  and Walker never substitutes another class's head or face.
- **Classic head skin visibility:** the separate head SKI is hidden only when
  a separate face rig loaded and covers the whole head (its mesh count is at
  least the head skin's mesh count). Later clients such as Psychic and Assassin
  in 1.8.4 ship a two-mesh face-features rig (`model人脸_0`, `model人脸_5`)
  while the four-mesh head SKI still carries the skull and hair; that head SKI
  stays visible. Rigs without a face package (Seeker through Stormbringer,
  Blood Spirit, and HD) draw the head from their own head skin.
- **Optional default customization INIs:** many reported clients do not ship
  `userdata/character/characterXY.ini` for the selected class/gender. When
  present, Walker reads the client's INI as before. When absent, Walker starts
  from neutral customization values and the first body variant actually
  available in that client; this does not invent a preset or a catalogue.
  Neutral customization sets every face slider to 128 (the native midpoint)
  and every face colour to white (`0xffffffff`), as in the native
  `LoadDefaultCustomizeData`. Zeroed sliders distorted the head mesh, and zero
  face colours multiply the face shaders to black and produce black heads or
  black facial features on new classes. Preset INIs are still read through
  the native zero-slider + white-colour preset path.
- **Default body design:** when `userdata/character/characterXX.ini` is absent
  for an SD class, `default_design` falls back to the client's own
  `userdata/character/lowpolydefault/characterXX.ini`. In 1.8.4 the root INIs
  only cover the new classes; the classic classes have their defaults in the
  low-poly folder.
  Neither a missing INI nor an INI body variant this client does not ship is
  raised as a warning; both use the native neutral fallback silently.
- **Head and face are independent capabilities:** a separate head SKI may be
  missing while face BON/SKI are present, or the entire separate face rig may
  be absent. Walker checks these assets independently. A missing separate head
  does not prevent loading a body or a face BON/SKI that can still attach to
  the body's head bone.
- **Legacy animation:** the 1.3.x reports contain SMD v5/v6 rigs with embedded
  tracks and no external STCK references. The later reports contain SMD v8/v9
  rigs with external STCK dependencies. Missing or invalid clips are isolated
  per action: an unresolved action keeps its bind pose while the remaining
  character remains spawnable.

  Each of the three 1.3.x reports parses 2,486 SMD action definitions across
  its available body rigs. Those SMD v5/v6 rigs carry embedded tracks: external
  STCK references and missing external tracks are both zero. The later
  external-track results for the mapped legacy rigs are:

  | `elements.data` | External references | Loaded | Missing / invalid |
  |---:|---:|---:|---:|
  | v70 | 7,244 | 7,210 | 34 |
  | v85 | 7,337 | 7,303 | 34 |
  | v127 | 10,187 | 10,153 | 34 |
  | v159 | 10,935 | 10,899 | 36 |
  | v268 | 12,328 | 12,279 | 49 |
  | v340 | 12,441 | 12,334 | 107 |
  | v402 | 13,008 | 12,901 | 107 |
  | v531 | 13,008 | 12,908 | 100 |
  | v585 | 13,043 | 12,171 | 872 |

  The 1.8.4/v585 Blademaster Female is the standout case: its base
  `武侠女.smd` has 778 actions whose names and track files carry an `ex_`
  prefix, while the 41-joint `武侠女.ecm` body skeleton still matches the
  unprefixed classic clips in `tcks_武侠女`. The prefixed clips in the sibling
  `tcks_武侠女ex` folder belong to the 139-joint `武侠女ex` rig and fail the
  joint-count check for the base body. Action resolution therefore tries the
  enhanced directory and authored path first, then the same clip with the
  `ex_` prefix stripped from the classic directory; the STCK joint-count
  validation in `ModelAsset` selects the clip that matches the loaded
  skeleton. On `pw184_e585_t223` this raises Blademaster Female from 0 loaded
  actions to **719 of 778**; the remaining 59 are authored-absent or
  incompatible clips.

  Character-rig resolution is deliberately strict: exact archive/loose path
  first, then a unique fallback only inside the same
  `models/players/形象/<character>/tcks_*` directory leaf. Character-rig
  lookups never use a directory+filename suffix from another character or a
  globally unique basename from another class/face rig. The STCK parser still
  validates the track data and exact joint count after lookup, so the
  `tcks_<class>ex` candidates are accepted only when their joint count matches
  the engine skeleton. The action row preserves the SMD action name and its
  exact read/parse/validation error when every candidate fails.

  The earlier post-fix manifest for v585 recorded the 778 base-female rows as
  rejected because the `ex_` fallback did not exist yet. Those rows are now
  loaded when the unprefixed classic clip is valid; the remaining missing
  actions in that client are reported with their exact reader/validator error.
  STCK parser diagnostics include the bone-track ID and track index,
  position/rotation channel, byte offset, and (for invalid key-time order) the
  adjacent key indexes and values. Joint-range errors include the offending
  track ID and skeleton joint count.
  tracks with IDs 0–138. Therefore 98 IDs (41–138) are outside the base
  41-joint skeleton's valid range. This is not a filename-only distinction:
  the sampled payloads are internally consistent with the 139-joint
  `武侠女ex` sibling reported by the diagnostic scan and cannot be used by the
  base rig. The 16 samples are illustrative, not a complete raw dump of all
  778 rejected actions.

- **Catalogue-dependent equipment:** the newly supplied v10 (`1.3.1`) raw
  binary now passes a complete 119-section walk to exact EOF, including 3,325
  `TALK_PROC` entries and the serialized 68-byte `SKILLTOME_SUB_TYPE` and
  148-byte `NPC_WAR_TOWERBUILD_SERVICE` arrays. Walker decodes 1,544 weapons,
  1,124 armor pieces, 163 fashion items, 117 face textures, 78 face shapes,
  138 hair entries, 247 flights and 45 mounts; its class table contains IDs
  0-7. The supplied v10 diagnostic reports 10/22 available legacy body rigs.
  Client 7 (v159) successfully decoded 2,742 weapons, 2,532 armor pieces,
  2,714 fashion items, 458 face textures, 157 face shapes, 435 hair entries,
  1,114 flights and 175 mounts, with class IDs 0-11. Raw-binary checks also
  parse the supplied v12 and v70 `elements.data` files all the way to EOF.
  Both use the same two serialized arrays after special blocks. The earlier
  reader skipped only the prefixes, so it interpreted the first array's count
  as the next table's count. The v70 file also matches a names-only v70 layout
  structurally; when candidates both reach EOF, the parser prefers the one
  with more explicit field mappings and still rejects equal-coverage
  disagreements. The supplied v13, v85 and v127 binaries now also pass their own revision-specific CountOnly walks to exact EOF (119, 169 and 197 tables respectively); these layouts are not interchangeable.
  The TALK_PROC correction is a separate structural fix, and these raw files
  do not validate every regional client that reports the same revision.
  The v268, v402 and v585 uploads have bounded, version-specific catalogue
  support. v268's 337 size-prefixed sections and v402's 403 MPPC sections
  reach exact EOF; catalogue record IDs were sampled across the field-bearing
  tables. v585's 437 MPPC sections and TALK_PROC also reach exact EOF; its
  Walker catalogue fields are decoded only for tables whose layouts were
  checked against the uploaded binary, while other lists remain opaque.
  v340 and v531 now also have bundled catalogue-prefix schemas: v340's
  self-describing SizedLists records decode with the same verified prefix
  fields as v585, and v531's MPPC rows are decompressed and decoded with the
  same prefix fields (with its own MONSTER/NPC record strides). Their table
  orders and field offsets were checked against the supplied binaries, so all
  classes and gender rigs get real catalogue starters and item lists.
- **Classes 12-17:** their names/races/gender restrictions remain metadata
  only in this Explorer. None of the supplied diagnostic sections reports a
  mapped body ECM/SKI for those IDs, so they are not exposed as spawnable
  characters and no rig mapping is inferred from their names.

For any class/gender, Walker derives availability from the selected client's
actual body ECM/SKI paths and existing gender restrictions. Numbered body
families (Psychic, Venomancer, Barbarian and Assassin) are enumerated by the
body IDs whose corresponding body SKI files actually exist. A missing optional
head/face file or unreadable `elements.data` catalogue does not erase a
valid body rig.

The current code still uses the known class-folder mapping for IDs 0-11. This
is not a general parser for arbitrary future race/class folder conventions.
The newer 1.8.9 16-bit folded item-class mask remains unimplemented; item masks
are not inferred by modulo arithmetic or guessed bit shifts.

## Client-data limits

The uploaded clients report `elements.data` revisions v10, v12, v13, v70,
v85, v127, v159, v268, v340, v402, v531 and v585; `tasks.data` revisions
move independently. Full CountOnly walks to exact EOF are verified for v10,
v12, v13, v70, v85 and v127, in addition to the previously parsed v159
client. The fresh v268 SizedLists file also reaches exact EOF. v340's
self-describing SizedLists stream reaches exact EOF across 382 unique blocks
(IDs 1..383, missing ID 59) and 95,912 rows; v531's MPPC stream reaches exact
EOF across 419 index/payload blocks and 106,113 indexed rows. Both terminate
in correctly parsed TALK_PROC sections. Walker now decodes both revisions
with a catalogue-prefix schema: v340 uses its serialized per-table strides,
and v531 decompresses each MPPC row with its own record strides. Only the
Walker-consumed prefix tables are decoded; unrelated tables stay opaque.

v402 and v585 use MPPC-compressed record indexes and separate exporter
control segments. For v402, and for the Walker-consumed catalogue tables in
v585, first/middle/last decoded IDs match the serialized indexes. The v585
schema deliberately leaves unrelated tables opaque rather than assigning
them unverified record strides. v12 and v70 both contain the 68-byte
skill-tome subtype array after table 20's variable block and the 148-byte NPC
tower-build service array after table 100's control block. The v70
duplicate-revision candidates are disambiguated in favor of the layout with
explicit field mappings. These measurements validate the supplied binaries
only; another regional client with the same header still requires its own
fingerprint and walk. Body discovery does not depend on these tables: Walker
checks the selected client's body ECM/SKI paths directly.

A full catalogue inventory across the 12 clients found a few stale shipped
references that are data gaps in the clients, not parser errors: five
low-level weapon items (IDs 77, 2866, 2867, 4532, 4720) point at
`长兵/棍杖/...` or `长鞭/...` paths whose models are absent from every archive
(only `初始武器/木棍/木棍.ecm` exists for one of them), and the test/reserved
mounts (ID 39206 and 58782/58783/61627-61630) point at absent `萌萌.ecm` and
`北美骑宠预留` models. Nine Head-slot armor entries are native head overrides
(their `realname` 铜盔/布巾 selects a head skin, not a body armor SKI), so they
are not missing armor models. Walker keeps these gaps visible instead of
substituting another model.


## Walker diagnostics report

The **Walker → Diagnostics** subtab can scan several installed clients in one
run. Open **Select client folders…**, add the client folders to the selection,
remove any unwanted entries, and confirm with **Use selected folders**. Up to
12 unique folders are accepted. Press **Scan selected clients** to run the
background scan. Two progress bars track the active client's own completion and
the overall batch completion. The active client label also shows its current
phase, including each class/gender rig check and the additional character-model
probe. Compact per-client summaries appear directly in the tab.

Scanning does not write files automatically. Press **Export diagnostics + model manifest** to create three files beside the Explorer executable:

- Walker-Client-Diagnostics.txt — readable client identity, catalogue, model, rig and parser results.
- Walker-Model-Archive-Manifest.tsv.gz — compressed inventory of every models.pck directory member, including original path, package offset, stored/uncompressed sizes, extension, normalized-name collisions and split .pkx information. It records every parsed external STCK reference, its strict resolver result, matched path or rejected cross-rig candidate, and whether the track loaded or failed. For parsed rigs it includes BON bone/joint/hook records, SMD action timing and per-joint action settings, STCK version/frame/FPS and per-bone key counts/ranges/duration/compression. Each BON bone also carries SHA-256 hashes of its local and initial 4x4 transforms, and each hook has a local-matrix hash, so sibling rigs can be compared without uploading the archive.
- Walker-Model-Problem-Assets.tsv.gz — a bounded forensic sample of the actual assets needed to diagnose mismatches. It includes the parsed ECM/SMD/BON and referenced SKI dependencies for discovered rigs, selected body/head/face SKIs for mapped rigs, malformed STCK files whose archive member was found but failed parsing/validation, and up to 16 rejected alternate-rig STCK candidates per mapped/discovered rig. Every raw asset row includes its archive path, byte length, SHA-256 and hex-encoded bytes. The raw-file budget is capped at 8 MiB per client; rows beyond the cap are explicitly marked as skipped with their length and hash.

The forensic sidecar does **not** copy models.pck or export geometry/texture payloads wholesale. The only raw bytes are the selected small model dependencies and individual animation clips described above. The complete archive member path/size inventory remains in the metadata manifest, even when a raw asset is skipped by the forensic byte cap.

For unfamiliar character folders under models/players/形象, diagnostics parses up to 512 additional ECM candidates and records SMD/BON versions, skeleton counts, bone names and parent indices, joint names/relationships, hook names and action-track references. A further pass parses up to 2,048 SKI files from character folders that have at least one parsed rig and compares each skin with every mapped/discovered BON skeleton in that folder. For v9+ SKIs it uses the renderer's bone-name palette remapper; older SKIs use native BON order. It checks active weighted-vertex joint indices, rigid-mesh bone IDs and non-finite/negative weights. This lets us compare base and alternate rigs such as 武侠女 and 武侠女ex without automatically switching Walker to a different ECM.

In a development target/debug or target/release run, the portable root resolves back to the project root.

Each client section includes the detected client folder and release/build
identity, executable fingerprint and PE version details, data-file revisions,
available PCK inventory and version markers, plus any catalogue tables and
class IDs the current parser could read. v340 and v531 additionally run
self-describing SizedLists/MPPC directory probes; a successful exact-EOF
result verifies list/index/payload boundaries and TALK_PROC only, not catalogue
field offsets or decoded record values. The model
discovery subsection counts common model/rig/texture file extensions and lists
candidate folders under models/players/. It combines indexed models.pck members
with a bounded scan of loose player files (up to 50,000 files). Folder names
remain discovery clues only, not guessed class mappings. For each mapped
class/gender, it checks the default character INI when present, enumerates body
IDs from actual body SKI files, and checks separate head SKI and face BON/SKI
capabilities independently. It parses the body ECM/SMD/BON and available face
resources, and records external STCK action-track references that loaded or
failed. Missing or invalid action tracks are listed with the action name and
resolved path (up to 8 examples per rig), while total counts are retained.

A second pass parses other ECMs discovered under models/players/形象 (up to 512
files), not just the 22 legacy body paths already mapped by Walker. The
metadata sidecar records their skeleton bone names/parent links, joint and
hook relationships, SMD action lists, external track-path resolution, and
warnings or parse failures. This is intended to expose enough rig structure to
reverse-map newer classes without sending the underlying archive.

A third pass parses up to 2,048 SKI files from character folders that have at
least one parsed rig, and compares each skin with every mapped or discovered
BON skeleton in that same folder. For v9+ SKIs it calls the renderer's own
bone-name palette remapper; older SKIs use native BON bone order. It checks
active weighted-vertex joint indices against the SKI palette (including the
model slot), checks rigid-mesh bone IDs against the BON bone array (including
its final model slot), and reports non-finite/negative weights. The SKI header's
BON-size/type value is preserved as an informational hint and is not alone used
to reject a pairing. Non-identity name remaps and unresolved names are exported
as SKIN_BONE_MAP records; SKIN_MATCH rows report compatible/incompatible
pairings and the exact checks. This is specifically meant to compare base and
alternate rigs such as 武侠女 and 武侠女ex, without automatically changing
the character's selected ECM or SKI.

The diagnostic scan reads the selected installations without modifying them.
The main metadata manifest contains paths and structural facts only. The separate
problem-assets sidecar contains only the explicitly selected raw ECM/SMD/BON/SKI
dependencies and individual STCK clips described above, subject to its per-client
8 MiB raw-byte limit; it never contains a full PCK archive, mesh geometry or
texture payload collections.

## Split `litmodels.pck` and the later-client archive layout

From the 1.5.2 client on, `litmodels.pck` is cut at the 2 GiB container limit
and continues in `litmodels.pkx` (and `litmodels.pkx1` in 1.7.8 and later).
Walker's object collision opened only the first file, so the trailer, the entry
table and every scenery BMD stored past the first piece were unreachable. The
worker now reads the whole package with the shared split-aware reader
(`pck::Package`), which follows `.pkx`, `.pkx1`, ... and reads each entry from
the piece that holds it.

Measured on the supplied corpus: 5 of the 12 clients ship a split
`litmodels.pck` (2 pieces for v127-v340, 3 pieces for v402-v585). The last
`.bmd` member of every one of the 19 pieces reads and parses. Before the fix
the package could not even list its directory, because the entry table lives
in the final piece.

### Supplemental `models2.pck`

Five supplied clients also ship `models2.pck` (+ `.pkx`). Its members are
namespaced `models2/...` and the player content under it is the HD set
(`models2/players/形象/通用高模/<character>/...`). The classic character
clips that the base rigs ask for (for example `时装动作_天使双手短刀_通用.stck`)
exist only in that HD tree, not in the classic `通用装备` tree, so supplying
them to a classic rig would swap a 41-joint rig's clip for an HD rig's clip.
SD bodies, faces, weapons and hangers stay on `models.pck`. Item skins
(`装备/...`) are the exception: from about v268 the client moved the whole
`装备` tree into `models2.pck` and left the classic bodies in `models.pck`.
SD therefore loads a body, face or weapon only from `models.pck`, and resolves
equipment by trying the classic path first and then the identical relative path
under `models2/`. In `pw166_e268_t176` `models.pck` holds no `装备` member at
all, and every starter armor SKI is found under `models2/players/装备/...`.

### Clients whose `elements.data` revision is not decoded

`pw172_e340_t187` (`elements.data` v340) and `pw180_e531_t198` (v531) are now
decoded with catalogue-prefix schemas alongside v402 and v585. Their weapons,
armor, fashion, flights, mounts, face/hair and class tables populate the
Walker item lists and starter loadouts; no ID or field is guessed outside the
verified prefix tables. Models still load from the client's archive, with
the `models2/players/装备/...` fallback where v340 moved that tree.

### Starter armor and default outfits

Every class ships its own default outfit. SD starters try the class/gender
`models/players/装备/<gender>/默认<slot>/<prefix>默认<slot>一级.ski` (with the
`models2/` and `新<gender>` lookups as fallbacks); HD starters try
`models2/players/装备/通用高模/<gender>/默认<slot>_<short>/<gender>通用默认<slot>一级.ski`
first. A usable class default set is selected as native default armor instead
of the shared three-set catalogue starter items, so different classes no
longer wear the same neutral armor. Catalogue level-1 items remain the
fallback when a class/gender default set is absent.

### Weapon models without their own clips

Weapons load in tolerant mode: an unavailable action track, or a combined
action whose base action is absent from the `.smd`, becomes a warning and the
weapon stays attached. The shipped Edgerunner `剑盾` (sword and shield) set
uses combined actions such as `火 -> 剑` while its `.smd` has no action of its
own; the strict player/equipment path would reject the model and leave the
character's hands empty. Body, face and armor assets stay strict.

Weapon attachment follows the native 1.8.4 `GetRight/LeftWeaponHookPos` and
`GetRight/LeftWeaponOwnHookPos`. The weapon's own hook is always `CC_weapon`
(with `CC_qiu` as the right-hand fallback); `CC_weapon1`/`CC_weapon2` are
model GFX hooks, not attachment hooks. The body parent hook depends on the
weapon major type: Nightshadow scythes (44879), Technician firearms (59831)
and Edgerunner sword/shield sets (59830) attach the right hand to
`HH_weapon`, and Edgerunner sword/shield attaches the left hand to
`HH_weapondun`. Those body hooks offset the model's `CC_weapon` pivot so the
handle lands at the hand. Psychic soulspheres are identified by the weapon's
`CC_qiu` hook and the body's `HH_qiu` hook instead of a fixed subtype ID; the
soulsphere attaches at body-root `HH_qiu` with its gendered stand/run/flight
action set, which positions the orb beside the shoulder.

### SD/HD model switch

The Walker character designer has a **Model detail** switch, `SD (classic)` /
`HD (通用高模)`. SD stays the default. HD is enabled only when the loaded
client's `models2.pck` ships at least one complete HD character rig, and it
uses only the HD tree:

- body rig `models2/players/形象/通用高模/<folder>/躯干/<stem>.ecm` and body
  skin `<stem>简化.ski`. The unsuffixed `<stem>.ski` beside the rig is an empty
  placeholder in every inspected client, so it is used only when the simplified
  skin is absent;
- head skin `models2/players/形象/通用高模/<folder>/头简化/头简化.ski`. The HD rig
  has no face package, so this head skin stays visible; only the classic head
  skin of a face-rigged SD body is hidden;
- equipment `models2/players/装备/通用高模/<gender>/<realname>/…一级.ski`, then
  `models2/players/装备/<gender>/…`, then `models2/players/装备/新<gender>/…`;
  starter default armor first tries the per-class default folder
  `通用高模/<gender>/默认<slot>_<short>/<gender>通用默认<slot>一级.ski`, then
  the class prefix and `男通用`/`女通用` fallbacks.
- older v8 equipment skins in `models2` carry no joint names and number their
  joints by the classic class skeleton (35 joints for 武侠男). Walker rewrites
  those joint numbers through the classic-to-HD bone name map when it binds
  them to the 108-bone HD skeleton; without that step the armor vertices follow
  the wrong bones and the armor stretches.

A class accepted by HD must have both its HD body ECM and its HD body SKI.
Classes absent from the HD tree keep their classic SD rig while HD mode stays
active for the covered classes, so they remain in the Designer list (1.8.4 has
9 HD rigs and 29 SD class/gender rigs). The switch itself is disabled only for
a client whose `models2.pck` holds equipment or NPCs only (for example
`pw166_e268_t176`).

The classic face BON/SKI, hair and eye assets are authored for the 41-joint
skeleton and are never mixed into an HD rig; HD uses its own head skin.

Measured on `pw184_e585_t223`: the HD tree holds 6,770 members and 9 complete
class rigs (`武侠男` 108 bones/664 actions, `武侠女` 115/570, `法师男` 108/395,
`法师女` 115/415, `妖兽男` 108/379, `妖精` 115/320, `妖猴男` 108/288,
`神机女` 115/354, `羽锋男` 108/452). Every parsed rig reads, every HD body,
head and equipment SKI parses, and every SKI joint name exists in its rig
skeleton (0 missing names). `walker_hd_models_read_and_assemble_for_every_client`
assembles each HD class through the same starter-loadout and assembly path the
Walker uses, per client.

### Starter spawn pass over the 12-client corpus

`walker_starter_spawn_assembles_for_every_client_class` builds the Walker's own
starter character for every class and gender the client ships, through
`starter_design` and `Character::assemble`. It counts the armor skins that were
actually planned and bound, so a client without a catalogue still proves its
default armor assets load.

Measured result over `U:\PW`: 12 clients, 240 rigs, 951 armor skins, 0 assembly
errors. 237 rigs wear all four armor slots. The three exceptions are authored
default-armor gaps, not read errors: Wildwalker in v340 and v531 ships no
default armor set, and Bard Female in v531 has three of the four. Every rig in
the 12 clients now has a decoded catalogue and carries a starter weapon.

### Headless read pass over the 12-client corpus

`walker_client_corpus_reads_every_required_file` runs the Diagnostics report
builder without the GUI, one section per client folder, and fails when an
archive cannot be opened, a present asset cannot be parsed, or a mapped rig
cannot prepare for drawing. Authored-absent clips are counted, not treated as
reader errors. It writes the full report beside the run.

```
PWE_WALKER_CORPUS=U:\PW cargo test --release --bin perfect-world-explorer \
  walker_client_corpus_reads_every_required_file -- --ignored --nocapture --test-threads=1
```

`PWE_WALKER_CORPUS_ONLY=<name>` restricts a run to matching client folders and
`PWE_WALKER_CORPUS_OUT=<dir>` chooses where the text report is written.

Measured result over `U:\PW` (v10-v585): 12 clients, 240 mapped rigs (IDs 0-16,
including Technician, Edgerunner, Wildwalker, Bard and Blood Spirit), 113,627
external action references, 1,394 missing/invalid (all authored-absent or
rejected cross-rig candidates such as the 778 `tcks_武侠女ex` requests of the
v585 41-joint Blademaster Female), and 0 archive, parse or draw-preparation
errors. Two smaller probes report the `models2` inventory and read the last
member of every split `litmodels` package.

## References

- [Wings of Rebirth HD customization notes](https://pwi.fandom.com/wiki/PWI_Wings_of_Rebirth/Content_Update_Patch_Notes) — HD mode is optional for Technician and Edgerunner, and classic customization remains available.
- [1.8.9 client reverse-engineering notes](https://forum.ragezone.com/threads/release-wip-pw-1-7-6-source-1-8-0-now-running-the-1-8-9-client-pw-oriental-build-10469-%E2%80%94-reaper-azure-dragon-log-in.1275720/) — new classes and folded 16-bit item class masks.
- [Wings of Rebirth 1.6.2 class update](https://evolvedpw.com/database/article/evolved-pwi-wings-of-rebirth-162) — Technician and Edgerunner race/gender restrictions.
- [Wildwalker class entry](https://pwi.fandom.com/wiki/Wildwalker) — Untamed race and male-only restriction.
- [Bard class entry](https://pwi.fandom.com/wiki/Bard) — Tideborn race.
- [1.8.9 class expansion](https://evolvedpw.com/database/article/new-update-189-client) — Blood Spirit and Azure Dragon race and gender details.
