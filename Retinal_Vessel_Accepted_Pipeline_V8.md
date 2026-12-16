# Continuity-Preserving Vessel Segmentation — **V8**

V8 = ethical Dice upgrade over **V7-clean**.

## Run
```bash
python scripts/run_v8_ethical_dice.py
# or resume pieces:
python scripts/run_v8_ethical_dice.py --skip-merged   # individual only
python scripts/run_v8_ethical_dice.py --skip-drive --skip-chase
```

## What changed vs V7
| | V7-clean | V8 |
|---|---|---|
| Merged backbone | DropoutUNet 16-ch, patch 128 | **MiT-B2**, patch 256 |
| Loss | clDice 0.10 | clDice **0.15** + skel-recall 0.05 |
| Inference | MC ensemble | **MC + TTA** |
| Data | metadata_v7_clean | same (no new leakage) |
| Individual | (in V66 cells) | DRIVE + CHASE OOF CRC |

## Notebook
**`Retinal_Vessel_Accepted_Pipeline_V8.ipynb`** — results already embedded (open & view without retrain).

## Results
See `Results/V66_Accepted/results_v8/V8_RESULTS_REPORT.md` and `V8_COMPARE_SUMMARY.csv`.

**Merged ALL test Dice: 0.767 (V7) → 0.845 (V8 learned+prune).**
