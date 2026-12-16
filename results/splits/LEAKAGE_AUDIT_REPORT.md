# Unified_Retinal_V4 → V7 Clean Leakage Audit

## Findings on original V4 / V7 run

### 1. Patient-ID overlap (train / val_cal / test)
- **PASS** — zero shared `patient_id` strings across splits.

### 2. Content-identical images (MD5) — REAL leakage / pollution
- Duplicate groups: **1** tracked; cross-split identical groups before fix: **1**.
- Example: `val_cal/FIVES_118_A.png` == `train/FIVES_34_A.png` (same bytes).
- Also several within-train / within-test duplicate pairs (same fundus saved under two names).

### 3. Non-unique `image_id`
- **50** FIVES IDs like `FIVES_11_A.png` appear in both train and test folders.
- Files differ (official FIVES train/test), but identical ID strings break caches if merges mix splits.

### 4. V7 methodological leakage (scorer / CRC)
- Previous V7 fit the gap scorer **and** CRC threshold on the **same** `val_cal` set → optimistic λ.
- Fix: patient-grouped half of `val_cal` for scorer CV; other half only for CRC.

## Clean split (this folder)
- Kept images: **927** (dropped **6** content dups).
- Splits: `{'val_cal': 94, 'train': 571, 'test': 262}`
- Checks: patient overlap PASS, unique record_id PASS, unique content hash across splits PASS.

## Dropped duplicates
- See `dropped_duplicates.csv` (6 rows).

### Cross-split content dups (before fix)

- val_cal/FIVES_118_A.png, train/FIVES_34_A.png


## V7-clean re-run (after fix)

Protocol:
- train **571**, val_cal **94** (scorer_fit 46 patients | crc_cal 46 patients, disjoint), test **262**
- CRC λ = **0.911** (budget 2 FP/img); realised on crc_cal ≈ **1.83** FP/img
- Scorer OOF-AUC on scorer_fit = **0.743**

| Setup | Dice | Betti-0 | path |
|---|---:|---:|---:|
| V7 leaky ALL learned+prune | 0.775 | 28.8 | 0.818 |
| **V7 clean ALL learned+prune** | 0.767 | 31.5 | 0.804 |
| V7 leaky DRIVE learned+prune | 0.788 | 8.7 | 0.802 |
| **V7 clean DRIVE learned+prune** | 0.789 | 9.2 | 0.782 |

Numbers moved only slightly after removing leakage — joining still helps a lot (Betti 148→31), but prior V7 was mildly optimistic.
