# Datasets (not shipped in this repository)

Place official datasets under a single root (default example):

```
$VR_DATA/
  DRIVE/                 # official train/ + test/ with 1st_manual
  CHASE_DB1/
  STARE/
  HRF/
  FIVES/
  Unified_Retinal_V4/    # merged multi-domain build used in the paper
```

Set the root once:

```bash
# Windows PowerShell
$env:VR_DATA = "F:\path\to\MedicalResearch"

# Linux / macOS
export VR_DATA=/path/to/MedicalResearch
```

## Leakage-free merged split (V8)

Use the cleaned metadata shipped with this release:

- `results/splits/metadata_v7_clean.csv` — **927** images after MD5 dedup  
- Splits: train **571** / val_cal **94** / test **262**  
- Patient-disjoint; unique `record_id = {split}__{image_id}`  
- Scorer fit patients ⊥ CRC calibration patients  

`image_path` / `mask_path` / `fov_path` columns may point to the authors’ absolute paths. Remap them to your local `Unified_Retinal_V4/{split}/images|masks|fov/` using `image_id` + `split`, or edit `VR_DATA` and rewrite paths before training.

Audit notes: `results/splits/LEAKAGE_AUDIT_REPORT.md`

## Individual protocols

| Dataset | Train | Test | Calibration |
|---------|------:|-----:|-------------|
| DRIVE | official 20 | official 20 | OOF on train only |
| CHASE_DB1 | 20 (protocol 20/8) | 8 | OOF on train only |

Images themselves must be obtained from the original dataset providers; this repo contains **code + reported tables + split CSV**, not fundus pixels.
