# Walker class and race compatibility

Walker must not infer a playable character from a class name alone. The loaded
client's `CHARRACTER_CLASS_CONFIG` entries provide the class IDs; Walker then
checks that the selected client contains a complete, known body model, body and
head skins, face BON/SKI assets, and a matching default customization INI.
Only combinations that pass both checks appear in the Race, Profession and
Gender selectors.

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

- **IDs 0-11:** these are the legacy rigs represented in the current assembly
  code. A class/gender pair is offered only when the selected client declares
  the class (when a readable class table exists) and all required model,
  skin, face and customization assets are present. Preferred starter equipment
  IDs are retained when valid; otherwise Walker selects a compatible level-1
  weapon and armor per slot from this client's catalogue, after checking that
  the referenced model and skin files actually exist.
- **IDs 12-17:** the catalogue reader retains their class-speed records
  and Walker lists classes detected in the selected client. They are not yet
  selectable as spawned characters: their classic/HD player-model paths,
  skin/skeleton relationships and class-specific equipment paths have not
  been mapped and verified.
- **Technician and Edgerunner HD mode:** these two classes introduced a
  separate high-poly customization system under
  `element/userdata/character/highpolycustomize`. The official patch notes
  explicitly say HD and classic customization coexist: users can turn HD Mode
  off and continue using the old model/customization workflow for these
  classes. Supporting them does not necessarily require implementing the HD
  renderer first; their classic rig paths should be recovered and validated
  independently. HD customization itself remains a separate unsupported
  format. Legacy equipment is not generally compatible with HD rigs and must
  not be attached to them.
- **Classes 16 and 17 item masks:** the 1.8.9 client uses a 16-bit item class
  field and folds classes 16+ into low bits, rather than extending the legacy
  one-bit-per-class mapping. Public reverse-engineering notes establish this
  behavior but do not provide a sufficiently validated per-class remapping.
  Walker must not infer that mapping from modulo arithmetic or item names;
  the exact encoding still needs to be recovered from real 1.8.9 item records
  and verified against the client.

For the currently assembled legacy classes (IDs 0-11), the loaded catalogue's
class-compatibility masks are applied when listing weapons, armor, flights,
mounts, face options and presets. The shift helper is bounds-checked. This
does **not** establish the encoding used by newer clients: reverse-engineering
notes for the 1.8.9 client report a 16-bit item-class field where IDs
16 and above are folded into low bits. Walker does not yet decode or claim compatibility for those
new-class item masks, and it does not offer those classes as spawned characters.

## Client-data limits

The bundled `elements.data` layouts cover selected revisions through v190.
A client with an unbundled revision is reported as unsupported by the catalogue
reader instead of being decoded with guessed offsets. In that case the module
cannot reliably know which classes or item records that client declares.
Expanding the schema list requires a matching layout and real-client validation;
other public CFG collections were deliberately not copied because their
record lengths disagreed with the layouts already validated in this branch.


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
available PCK inventory and version markers, plus the catalogue tables and
class IDs the current parser could read. For each mapped legacy class/gender,
it checks the default character INI, counts complete body/head/face variants,
parses the selected body ECM/SMD/BON and face BON/SKI resources, and records
the external STCK action-track references that loaded or failed. Missing or
invalid action tracks are listed with the action name and resolved path (up to
8 examples per rig), while total counts are retained.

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
