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
- **IDs 12-17:** the catalogue reader now retains their class-speed records
  and class masks, and Walker lists the classes detected in the selected
  client. They are not yet selectable as spawned characters: the player-model
  paths, skin/skeleton relationships and class-specific equipment paths have
  not been mapped and verified for these rigs.
- **HD customization:** Technician and Edgerunner-era clients introduced a
  separate high-poly customization system under
  `element/userdata/character/highpolycustomize`. It coexists with the
  legacy INI workflow and has a different data format. Legacy equipment
  models are not generally compatible with the HD rigs, so old rig/item paths
  must not be reused as a fallback.

For the currently assembled legacy classes (IDs 0-11), the loaded catalogue's
class-compatibility masks are applied when listing weapons, armor, flights,
mounts, face options and presets. The shift helper is bounds-checked. This
does **not** establish the encoding used by newer clients: reverse-engineering
notes for the 1.8.9 client report a remapped 16-bit item-class field for IDs
16 and above. Walker does not yet decode or claim compatibility for those
new-class item masks, and it does not offer those classes as spawned characters.

## Client-data limits

The bundled `elements.data` layouts cover selected revisions through v190.
A client with an unbundled revision is reported as unsupported by the catalogue
reader instead of being decoded with guessed offsets. In that case the module
cannot reliably know which classes or item records that client declares.
Expanding the schema list requires a matching layout and real-client validation;
other public CFG collections were deliberately not copied because their
record lengths disagreed with the layouts already validated in this branch.

## References

- [Wings of Rebirth HD customization notes](https://pwi.fandom.com/wiki/PWI_Wings_of_Rebirth/Content_Update_Patch_Notes) — separate high-poly customization storage and legacy-equipment compatibility warning.
- [Wings of Rebirth 1.6.2 class update](https://evolvedpw.com/database/article/evolved-pwi-wings-of-rebirth-162) — Technician and Edgerunner race/gender restrictions.
- [Wildwalker class entry](https://pwi.fandom.com/wiki/Wildwalker) — Untamed race and male-only restriction.
- [Bard class entry](https://pwi.fandom.com/wiki/Bard) — Tideborn race.
- [1.8.9 class expansion](https://evolvedpw.com/database/article/new-update-189-client) — Blood Spirit and Azure Dragon race and gender details.
