# Continuity-Preserving Retinal Vessel Segmentation & Safe Topological Joining (V8)

**Paper source-code release (Q1)** — segmentation + tip-anchored gap joining with conformal risk control (CRC).

This repository contains the **V8** reproducible pipeline used for the merged multi-domain experiment and the individual DRIVE / CHASE_DB1 protocols.

---

## Highlights

| Component | Description |
|-----------|-------------|
| Backbone (merged) | ImageNet-pretrained **MiT-B2** Transformer U-Net |
| Backbone (individual) | CLAHE **Dropout U-Net** |
| Joining | Tip-anchored bridges + HGB gap scorer + **CRC** (false merges / image) |
| Inference | MC dropout ensemble + **TTA** (`mc_tta_ensemble`) |
| Ethics | Clean splits, no test-label calibration, no leaky checkpoint reuse |

---

## Reported results (learned + prune unless noted)

### Merged Unified test (n = 262, 5 domains)

| Setup | Dice | Betti-0 | path_correct |
|-------|-----:|--------:|-------------:|
| V7-clean DropoutUNet (prior) | 0.767 | 31.5 | 0.804 |
| **V8 MiT-B2 (this release)** | **0.845** | **7.6** | **0.890** |

**Per-dataset Dice (V8 learned+prune)**

| DRIVE | CHASE_DB1 | STARE | HRF | FIVES | ALL |
|------:|----------:|------:|----:|------:|----:|
| 0.806 | 0.796 | 0.805 | 0.811 | 0.857 | **0.845** |

**Dice improve vs V7-clean (same clean split)**

| Dataset | V7 → V8 | Δ |
|---------|--------:|--:|
| ALL | 0.767 → 0.845 | **+0.078** |
| FIVES | 0.764 → 0.857 | +0.093 |
| CHASE_DB1 | 0.744 → 0.796 | +0.052 |
| STARE | 0.770 → 0.805 | +0.035 |
| HRF | 0.778 → 0.811 | +0.034 |
| DRIVE | 0.789 → 0.806 | +0.017 |

> Dice gains come mainly from the stronger MiT-B2 backbone + TTA. Joining primarily reduces fragmentation (Betti-0) and improves path connectivity.

### Individual datasets

| Protocol | Dice | Betti-0 (base → learned+prune) | n_test |
|----------|-----:|-------------------------------:|-------:|
| DRIVE (official) | 0.812 | 52.1 → **5.4** | 20 |
| CHASE_DB1 (20/8) | 0.795 | 48.6 → **15.4** | 8 |

Full tables: `results/` and notebook `Retinal_Vessel_Accepted_Pipeline_V8.ipynb`.

---

## Repository layout

```
vesselrepair/          # core library (data, models, CRC, tip-anchored joining, metrics)
scripts/
  run_v8_ethical_dice.py   # train + evaluate merged MiT-B2 + individual DRIVE/CHASE
  build_v8_notebook.py     # rebuild results notebook
results/
  merged_mitb2/            # merged Unified tables (CSV/JSON)
  individual_drive/
  individual_chase/
  splits/                  # metadata_v7_clean.csv + leakage audit
Retinal_Vessel_Accepted_Pipeline_V8.ipynb
DATA.md
requirements.txt
```

---

## Datasets (included)

Individual **and** merged data live under `data/` (~2.5 GB total):

| Folder | Type |
|--------|------|
| `data/DRIVE`, `CHASE_DB1`, `STARE`, `HRF`, `FIVES` | Individual |
| `data/Unified_Retinal_V4` | Merged multi-domain |

See **DATA.md**. Scripts default to `./data` (`VR_DATA` optional).

---

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

CUDA GPU recommended (MiT-B2 training). CPU can load reported CSVs / notebook without retraining.

---

## Reproduce

1. Datasets are already in `data/` (or set `VR_DATA`).
2. Inspect reported numbers (no GPU needed):

```bash
python -c "import pandas as pd; print(pd.read_csv('results/V8_COMPARE_SUMMARY.csv'))"
```

3. Open `Retinal_Vessel_Accepted_Pipeline_V8.ipynb` for embedded tables.

4. Full retrain + eval (GPU, several hours):

```bash
python scripts/run_v8_ethical_dice.py
# pieces:
python scripts/run_v8_ethical_dice.py --skip-merged
python scripts/run_v8_ethical_dice.py --skip-drive --skip-chase
python scripts/run_v8_ethical_dice.py --smoke   # wiring check only
```

Default outputs write under `results/` and local `Checkpoints_v8/` (gitignored).

---

## Method (short)

1. **Segment** with domain-balanced MiT-B2 (merged) or Dropout U-Net (individual).  
2. Extract **tip-anchored** gap candidates (background-only paths).  
3. Score bridges with a gradient-boosted model trained on **train / OOF** candidates.  
4. Accept bridges under **CRC** with budget α ≈ 2 false merges / image (verified false merges only).  
5. Optional small-fragment prune; report Dice, clDice, Betti-0, path connectivity, bridge precision.

Leakage controls: content-deduplicated Unified split; patient-disjoint folds; scorer patients disjoint from CRC patients (merged); individual CRC uses train OOF only.

---

## Leakage-free training validation

Hard audit verdict: **NO HARD TEST LEAKAGE** (PASS=31, FAIL=0).

| Artifact | Path |
|----------|------|
| PDF report | [`results/V8_HARD_LEAKAGE_AUDIT.pdf`](results/V8_HARD_LEAKAGE_AUDIT.pdf) |
| Full checklist (MD) | [`results/splits/V8_HARD_LEAKAGE_AUDIT.md`](results/splits/V8_HARD_LEAKAGE_AUDIT.md) |
| CI validation report | [`results/splits/V8_LEAKAGE_FREE_VALIDATION.md`](results/splits/V8_LEAKAGE_FREE_VALIDATION.md) |

Local / CI check (no GPU, metadata only):

```bash
python scripts/validate_leakage_free_v8.py \
  --meta results/splits/metadata_v7_clean.csv \
  --out-dir results/splits
```

GitHub Actions workflow: [`.github/workflows/leakage_validation.yml`](.github/workflows/leakage_validation.yml)  
Fails the PR/push if any patient-ID or MD5 cross-split contamination is detected.

Optional full disk MD5 recheck (needs images under `data/` or absolute paths):

```bash
python scripts/validate_leakage_free_v8.py --meta results/splits/metadata_v7_clean.csv --with-images
```

---

## Citation

If you use this code, please cite the accompanying paper (update with final venue/DOI):

```bibtex
@article{segment_joining_v8,
  title   = {Continuity-Preserving Retinal Vessel Segmentation and Safe Topological Joining},
  author  = {/* authors */},
  year    = {2026},
  note    = {Code: https://github.com/rahat300809/segment_-_Joining}
}
```

---

## License

Research / academic use. Dataset licenses remain with the original providers (DRIVE, CHASE_DB1, STARE, HRF, FIVES).
