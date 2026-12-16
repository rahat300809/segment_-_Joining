# Unified_Retinal_V4: Standardized Multi-Domain Retinal Vessel Benchmark

**Total Images:** 933 annotated color fundus photographs with binary vessel ground truth and Field-of-View (FOV) masks.
**Sources Merged:** `DRIVE` (40), `CHASE_DB1` (28), `STARE` (20), `HRF` (45), `FIVES` (800).

## Split Summary (Zero Patient / Eye Leakage)
| Split | Count | Purpose |
|---|---:|---|
| `train` | 576 | Multi-domain backbone training (`WeightedRandomSampler` domain-balanced) |
| `val_cal` | 94 | Early stopping, gap scorer training, & Conformal Risk Control calibration |
| `test` | 263 | Strictly held-out final evaluation (preserves official DRIVE, CHASE, HRF, FIVES test sets) |

## Canonical Preprocessing
1. **FOV Tight Cropping:** Each image is cropped to its FOV bounding box (+8 px margin) to eliminate dead black borders.
2. **Scale Normalization (`<= 1024 px`):** Ultra-high-resolution datasets (`HRF` 3504 px, `FIVES` 2048 px) are isotropically downsampled to longest edge `1024 px` using `cv2.INTER_AREA` for RGB and `cv2.INTER_AREA >= 0.25` for binary vessel masks to preserve thin capillary connectivity (`Betti-0`) without nearest-neighbor aliasing. Datasets `<= 1024 px` (`DRIVE`, `CHASE_DB1`, `STARE`) preserve native pixel fidelity.

## Directory Layout
```
Unified_Retinal_V4/
  train/{images, masks, fov}/*.png
  val_cal/{images, masks, fov}/*.png
  test/{images, masks, fov}/*.png
  metadata.csv
  splits.json
  README_DATASET.md
  DATASHEET.md
  CITATION.md
```

## Publish Checklist
1. Zip or upload the entire `Unified_Retinal_V4/` folder (keep split folders + metadata).
2. Include `README_DATASET.md`, `DATASHEET.md`, `CITATION.md`, `metadata.csv`, and `splits.json`.
3. Preserve attribution to DRIVE / CHASE_DB1 / STARE / HRF / FIVES authors (see `CITATION.md`).
4. Confirm each source dataset’s redistribution terms before Hugging Face / Zenodo release.
