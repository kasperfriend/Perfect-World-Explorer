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
availability is still driven by class records in the selected client, not by
assuming every client has the full roster. Unrecognised IDs are retained as
numeric IDs and reported without inventing a name or race.

## What Walker can assemble today

The 12 uploaded diagnostics cover clients labelled 1.3.1, 1.3.6, 1.3.9,
1.4.4, 1.4.8, 1.5.2, 1.5.5, 1.6.6, 1.7.2, 1.7.8, 1.8.0 and 1.8.4. The
executable fingerprints are mostly unverified, so these labels should be
understood as the diagnostic folder/build labels and data revisions, not as
independently authenticated executable versions.

- **Class IDs 0-7:** the classic Blademaster, Wizard, Psychic, Venomancer,
  Barbarian, Assassin, Archer and Cleric body-folder mappings are present in
  the inspected clients in varying combinations. The oldest three clients
  contain only the older body folders; combinations whose ECM/SKI files are
  absent are not offered.
- **Class IDs 8-11:** Seeker, Mystic, Duskblade and Stormbringer are not merely
  future catalogue entries in this client set. The 1.4.x-and-later reports
  show their actual body ECM/SKI assets. In the 1.5.2-1.8.4 group, those eight
  male/female body rigs are parseable, but their separate head SKI and face
  BON/SKI files are absent. Walker therefore assembles the body from that
  character's own files, omits the separate face model, and disables facial
  customization controls. It never substitutes a different class's head or
  face.
- **Optional default customization INIs:** many reported clients do not ship
  `userdata/character/characterXY.ini` for the selected class/gender. When
  present, Walker reads the client's INI as before. When absent, Walker starts
  from neutral customization values and the first body variant actually
  available in that client; this does not invent a preset or a catalogue.
- **Head and face are independent capabilities:** a separate head SKI may be
  missing while face BON/SKI are present, or the entire separate face rig may
  be absent. Walker checks these assets independently. A missing separate head
  does not prevent loading a body or a face BON/SKI that can still attach to
  the body's head bone.
- **Legacy animation:** the 1.3.x reports contain SMD v5/v6 rigs with embedded
  tracks and no external STCK references. The later reports contain SMD v8/v9
  rigs with external STCK dependencies. Missing or invalid external tracks are
  handled per action: that action uses its bind pose while the remaining body
  rig remains drawable. The 1.8.4 Blademaster Female report has 778 external
  references and none loaded; that is an animation limitation, not a reason to
  reject the whole body.
- **Catalogue-dependent equipment:** none of these 12 reports yielded a
  readable class table or Walker weapon/armor/fashion/flight/mount catalogue
  from `elements.data`. Walker therefore cannot truthfully promise native
  starter equipment, catalogue presets, class speeds or item-mask validation
  for these clients. The body remains spawnable without that catalogue, but
  catalogue-only equipment is omitted. This does not mean those game clients
  themselves lack equipment; it means the current reader has not decoded the
  supplied data revisions.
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

The uploaded clients report `elements.data` revisions from v10 through
v585, with `tasks.data` revisions moving independently. Those files did not
match the bundled catalogue layouts, so Walker reports the revision and stops
instead of guessing record offsets. This no longer blocks body discovery:
the body ECM/SKI inventory is checked directly. Catalogue-dependent equipment
and class tables remain unavailable until each data revision has a validated
reader.


## Walker diagnostics report

The **Walker → Diagnostics** subtab can scan several installed clients in one
run. Open **Select client folders…**, add the client folders to the selection,
remove any unwanted entries, and confirm with **Use selected folders**. Up to
12 unique folders are accepted. Press **Scan selected clients** to run the
background scan; compact per-client summaries appear directly in the tab.
Scanning does not write a file automatically. Press **Export to text file** to
create the single organized `Walker-Client-Diagnostics.txt` report beside the
Explorer executable. In a development `target/debug` or `target/release` run,
the portable root resolves back to the project root.

Each client section includes the detected client folder and release/build
identity, executable fingerprint and PE version details, data-file revisions,
available PCK inventory and version markers, plus any catalogue tables and
class IDs the current parser could read. For each mapped class/gender, it checks
the default character INI when present, enumerates body IDs from actual body
SKI files, and checks separate head SKI and face BON/SKI capabilities
independently. It parses the body ECM/SMD/BON and available face resources, and
records external STCK action-track references that loaded or failed. Missing
or invalid action tracks are listed with the action name and resolved path (up
to 8 examples per rig), while total counts are retained.

The report is a compact text diagnostic, not a copy of game assets. It reads
the selected installations without modifying them. The scan is bounded to 12
client folders and omits bulk binary data, texture contents and long asset
inventories so the useful parser and compatibility findings remain readable.

## References

- [Wings of Rebirth HD customization notes](https://pwi.fandom.com/wiki/PWI_Wings_of_Rebirth/Content_Update_Patch_Notes) — HD mode is optional for Technician and Edgerunner, and classic customization remains available.
- [1.8.9 client reverse-engineering notes](https://forum.ragezone.com/threads/release-wip-pw-1-7-6-source-1-8-0-now-running-the-1-8-9-client-pw-oriental-build-10469-%E2%80%94-reaper-azure-dragon-log-in.1275720/) — new classes and folded 16-bit item class masks.
- [Wings of Rebirth 1.6.2 class update](https://evolvedpw.com/database/article/evolved-pwi-wings-of-rebirth-162) — Technician and Edgerunner race/gender restrictions.
- [Wildwalker class entry](https://pwi.fandom.com/wiki/Wildwalker) — Untamed race and male-only restriction.
- [Bard class entry](https://pwi.fandom.com/wiki/Bard) — Tideborn race.
- [1.8.9 class expansion](https://evolvedpw.com/database/article/new-update-189-client) — Blood Spirit and Azure Dragon race and gender details.
