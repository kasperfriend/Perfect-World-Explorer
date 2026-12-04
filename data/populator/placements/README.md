# Populator placement datasets

Converted server placements are stored here by release label:

```text
placements/
  1-4-2/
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

The importer reads every map-local `npcgen.data` and matching `path.sev`,
validates the supported NPCGEN formats (5–11), controller activation, route
references and file boundaries, then writes only the compact converted
placement/route records. It does not copy server archives or proprietary game
assets into the application. NPC and monster templates are resolved against
the currently selected client's own `elements.data` at runtime.

No server placement datasets are bundled by default. Users import data from
their own server files; redistribution rights for converted game data remain
the user's responsibility.
