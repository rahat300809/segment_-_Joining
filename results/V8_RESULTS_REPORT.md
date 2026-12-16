# V8 Ethical Dice Upgrade — Full Results

## Ethics (কী করা হয়নি)
- Test labels দিয়ে threshold / CRC / scorer fit করা হয়নি
- Leaky V4 MiT task weights reuse করা হয়নি (শুধু ImageNet init)
- Clean `metadata_v7_clean` (MD5-dedup, unique `record_id`)
- Merged: patient-disjoint train/val/test + scorer_fit ⊥ crc_cal
- Individual: scorer/CRC শুধু train OOF-এ

## Ethical upgrades (কী করা হয়েছে)
1. Merged backbone: **MiT-B2 TransformerUNet** (ImageNet)
2. soft-clDice **0.15** + skeleton-recall **0.05**
3. Patch **256**, domain-balanced train, wider val threshold grid
4. Inference: **MC + TTA** (`mc_tta_ensemble`)
5. Individual DRIVE/CHASE: CLAHE DropoutUNet + OOF CRC

## Headline comparison (learned + prune where noted)

| Setup | Dice (base) | Dice (learned+prune) | Betti-0 (base→prune) | path (prune) | n_test |
|---|---:|---:|---:|---:|---:|
| **V7-clean DropoutUNet merged** | 0.764 | 0.767 | 147.5 → 31.5 | 0.804 | 262 |
| **V8 MiT-B2 merged** | **0.844** | **0.845** | **40.9 → 7.6** | **0.890** | 262 |
| V8 individual DRIVE | 0.812 | 0.812 | 52.1 → 5.4 | 0.817 | 20 |
| V8 individual CHASE | 0.795 | 0.795 | 48.6 → 15.4 | 0.824 | 8 |

**Merged Dice gain vs V7-clean: +0.078 (+7.8 points)** — backbone/TTA, not joining tricks.

## V8 merged — all methods (n=262)

| Method | Dice | clDice | Betti-0 | path |
|---|---:|---:|---:|---:|
| Backbone | 0.8443 | 0.8642 | 40.95 | 0.834 |
| Tip-anchored + prob | 0.8452 | 0.8660 | 15.28 | 0.880 |
| Hysteresis | **0.8501** | 0.8728 | 26.96 | 0.857 |
| Learned + prune | 0.8450 | 0.8660 | **7.58** | **0.890** |

## V8 merged — per dataset (base / learned+prune Dice)

| Dataset | base Dice | learned+prune Dice | Betti prune |
|---|---:|---:|---:|
| DRIVE | 0.806 | 0.806 | 2.55 |
| CHASE_DB1 | 0.796 | 0.796 | 4.88 |
| STARE | 0.806 | 0.805 | 2.40 |
| HRF | 0.811 | 0.811 | 18.53 |
| FIVES | 0.856 | 0.857 | 6.67 |

## Individual notes
- DRIVE Dice ~0.812 (V66 separate ~0.823 was stronger on in-domain Dropout; V8 adds TTA/CRC topology).
- Joining mainly cuts Betti (DRIVE 52→5.4), not Dice — expected.

## Artifacts
- Script: `scripts/run_v8_ethical_dice.py`
- Results: `Results/V66_Accepted/results_v8/`
- Checkpoints: `Results/V66_Accepted/Checkpoints_v8/` (local; `*.pth` gitignored)
