# Populator placement datasets

Bundled converted server placements are discovered here by release label. User-imported datasets are stored in the writable per-user data directory (`%LOCALAPPDATA%\\PerfectWorldExplorer\\Populator\\placements` on Windows), so installing the viewer under a read-only directory does not block importing.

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

The release label (for example `1.4.2`) is user supplied and is intentionally
separate from the binary `npcgen.data` format version recorded in each map's
metadata. A converted release is selected explicitly in Populator settings;
the active client build never selects or silently substitutes a placement
release.

The importer requires the matching server `elements.data` in a supported v7, v27, v156 or v159 layout, reads every map-local `npcgen.data` and matching
`path.sev`, validates the supported NPCGEN formats (5–11), controller
activation, route references and file boundaries, then writes only the compact
converted placement/route records. It fingerprints each server template's
model path and refuses to render a placement when the selected client's
same-ID template points at a different model. It does not copy server
archives or proprietary game assets into the application. NPC and monster templates are resolved against
the currently selected client's own `elements.data` at runtime.

The selected release is remembered in the per-user `selected_release.txt` next to the imported datasets. User datasets take precedence over a bundled dataset with the same release label.

No server placement datasets are bundled by default. Users import data from
their own server files; redistribution rights for converted game data remain
the user's responsibility.
