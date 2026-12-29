# Populator placement datasets

Converted server placements are stored here when the application directory is writable, which makes them easy to commit and ship. If the application is installed in a read-only directory, imports go to `%LOCALAPPDATA%\\PerfectWorldExplorer\\Populator\\placements` on Windows.

```text
placements/
  1.4.2/
    release.txt
    world/
      placements.pwp
      metadata.txt
    a01/
      placements.pwp
      metadata.txt
```

Bundled datasets are generated from the real server `npcgen.data`, `path.sev`
and `elements.data` files of eight releases:

| Release | `elements.data` | NPCGEN maps | Spawns | Patrol routes |
| --- | --- | --- | --- | --- |
| `1.3.1` | v10 | 40 | 36,946 | 1,246 |
| `1.3.6` | v10 | 51 | 40,467 | 1,383 |
| `1.4.2` | v27 | 43 | 42,970 | 2,130 |
| `1.4.6` | v80 | 58 | 49,206 | 2,525 |
| `1.4.8` | v85 | 65 | 50,781 | 2,536 |
| `1.5.1` | v101 | 67 | 51,723 | 2,726 |
| `1.5.3` | v145 | 74 | 56,712 | 2,591 |
| `1.5.5` | v156 | 77 | 57,673 | 2,705 |

The release label (for example `1.4.2`) is user supplied and is intentionally
separate from the binary `npcgen.data` format version recorded in each map's
metadata. A converted release is selected explicitly in Populator settings
with **Use server placements from:**; the active client build never selects or
silently substitutes a placement release.

The importer reads server `elements.data` in v7, v10, v27, v80, v85, v101,
v145, v156 and v159 layouts, reads every map-local `npcgen.data` and matching
`path.sev`, validates the supported NPCGEN formats (4–11), controller
activation, route references and file boundaries, then writes only the compact
converted placement/route records. Degenerate `path.sev` segments with
non-finite Bezier controls or lengths are rebuilt as straight lines between
their endpoints so the rest of the map still imports. Each server template's
model path is decoded as GBK, normalized and fingerprinted; a placement is
refused when the selected client's same-ID template points at a different
model. The importer does not copy server archives or proprietary game assets
into the application. NPC and monster templates are resolved against the
currently selected client's own `elements.data` at runtime, and the server's
own table membership decides whether a placement is an NPC or a monster.

The **Spawn mobs** checkbox in Populator settings controls monster placements.
When it is off, only NPC placements stream in. When it is on, monster
placements stream in with NPC placements and walk the `path.sev` patrol route
attached to their `npcgen.data` record at the server's 8 units/s sampled
speed. The server loop type is respected: `0` stops at the route end, `1`
returns along the route (ping-pong) and `2` loops from the start.

The selected release is remembered separately in the per-user
`PerfectWorldExplorer/Populator/selected_release.txt`, so a personal setting
is not accidentally committed with distributable datasets. The active
writable import store takes precedence, followed by any older per-user imports
and then these bundled datasets with the same release label.

Users can also import their own server config folder. Importing a release label
that already exists replaces that converted release only after the new files
validate and stage successfully. Redistribution rights for converted game data
remain the user's responsibility.
