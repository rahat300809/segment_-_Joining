# Datasheet for Unified_Retinal_V4

## Motivation
Retinal vessel segmentation & topology repair models frequently overfit to single-scanner resolutions (e.g. DRIVE 584x565 vs HRF 2336x3504). `Unified_Retinal_V4` harmonizes five public benchmarks under a unified FOV-normalized format with strict patient-disjoint splits for reproducible Q1 benchmarking and calibration.

## Composition
- **Instances:** 933 paired `(RGB fundus image, binary vessel mask, binary FOV mask)` triplets.
- **Disease Coverage:** Healthy, Diabetic Retinopathy (`D`/`DR`), Glaucoma (`G`), Age-related Macular Degeneration (`A`), and mixed clinical pathologies (`DRIVE`, `STARE`).
- **Confidentiality & Leakage Prevention:** `CHASE_DB1` left/right eye pairs (`01L/01R..14L/14R`) and `HRF` subject IDs (`01..15`) are strictly grouped within a single split. `splits.json` verifies zero `patient_id` overlap across `train`, `val_cal`, and `test`.

## Licensing & Redistribution
Users publishing derived benchmarks should preserve attribution to the original dataset authors (Staal et al. DRIVE 2004; Owen et al. CHASE_DB1 2009; Hoover et al. STARE 2000; Budai et al. HRF 2013; Jin et al. FIVES 2022) and verify target repository terms.
