# V8 — Ethical Dice upgrade from V7-clean

## Goal
Raise **Dice** without leakage or test-set peeking, while keeping tip-anchored joining + CRC.

## Why V7 Dice was low (~0.76)
V7-clean used a small **DropoutUNet** with **128×128** patches. Joining improves Betti/path, not Dice much. Prior V4 MiT-B2 on (leaky) Unified reached ~**0.86** Dice — backbone capacity is the main lever.

## Ethical changes in V8
1. **MiT-B2** (`transformer_unet`) with **ImageNet** encoder init only — **no** reuse of leaky V4 task checkpoints.
2. Train only on **`metadata_v7_clean.csv`** (MD5-deduped, unique `record_id`).
3. **Patient-disjoint** train / val_cal / test; **scorer_fit ⊥ crc_cal** patients.
4. Loss: BCE+Dice + **soft-clDice 0.15** + light **skeleton recall 0.05**.
5. Patches **256**, domain-balanced sampler, Cosine LR, early stop on val Dice.
6. Inference: **`mc_tta_ensemble`** (MC dropout ensemble + dihedral TTA) — disclosed.
7. Thresholds / CRC / scorer fit **never** use test labels.
8. **Individual** DRIVE & CHASE: CLAHE DropoutUNet, held-out train patients for val_cal only.

## Arms
| Protocol | Train | Test |
|---|---|---|
| `merged_mitb2` | Unified clean 571 | Unified clean 262 (5 domains) |
| `individual_drive` | Official DRIVE train (minus 4-patient val) | Official DRIVE test 20 |
| `individual_chase` | CHASE 20/8 train (minus val patients) | CHASE test 8 |

## Script
`scripts/run_v8_ethical_dice.py`
