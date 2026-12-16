# Datasets (included under `data/`)

This release ships **individual** sources and the **merged** Unified build used in V8.

```
data/
  DRIVE/                 # official individual (~29 MB)
  CHASE_DB1/             # individual (~2 MB)
  STARE/                 # individual (~32 MB)
  HRF/                   # individual (~106 MB)
  FIVES/                 # individual (~1.7 GB)
  Unified_Retinal_V4/    # merged multi-domain (~0.75 GB)
```

Default path for scripts: repo `data/` (override with `VR_DATA` if needed).

```bash
# optional override
export VR_DATA=/path/to/data   # Linux/macOS
$env:VR_DATA = "F:\path\to\data"  # Windows
```

## Merged protocol (V8)

- Split CSV: `results/splits/metadata_v7_clean.csv` (927 images after MD5 dedup)
- train **571** / val_cal **94** / test **262**
- Images resolved from `data/Unified_Retinal_V4/{split}/images|masks|fov/`

## Individual protocols

| Dataset | Role in V8 |
|---------|------------|
| DRIVE | Official train/test individual experiment |
| CHASE_DB1 | Protocol 20/8 individual experiment |
| STARE, HRF, FIVES | Included for completeness / Unified construction |

## License note

Fundus images remain under the **original dataset licenses**. Redistribution here is for paper reproducibility of this code release; cite the original dataset papers when using the images.
