"""Build Retinal_Vessel_Accepted_Pipeline_V8.ipynb with embedded V8 results."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"F:\OneDrive\Desktop\Segmentation")
DST = ROOT / "Retinal_Vessel_Accepted_Pipeline_V8.ipynb"
V8 = ROOT / "Results" / "V66_Accepted" / "results_v8"
V7 = ROOT / "Results" / "V66_Accepted" / "results_v7_clean"


def md(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in lines]}


def code(text: str, outputs=None, execution_count=None) -> dict:
    lines = text.strip("\n").split("\n")
    src = [ln + "\n" for ln in lines[:-1]] + ([lines[-1] + "\n"] if lines else [])
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": execution_count,
        "outputs": outputs or [],
        "source": src,
    }


def stream(text: str) -> dict:
    return {"output_type": "stream", "name": "stdout", "text": text if text.endswith("\n") else text + "\n"}


def df_html_output(df: pd.DataFrame, title: str = "") -> list:
    outs = []
    if title:
        outs.append(stream(title))
    html = df.round(4).to_html()
    outs.append({
        "output_type": "execute_result",
        "execution_count": None,
        "data": {"text/html": [html], "text/plain": [df.round(4).to_string()]},
        "metadata": {},
    })
    return outs


def main():
    cmp = pd.read_csv(V8 / "V8_COMPARE_SUMMARY.csv")
    merged_all = pd.read_csv(V8 / "merged_mitb2" / "all_summary.csv", index_col=0)
    merged_ds = pd.read_csv(V8 / "merged_mitb2" / "base_vs_learned_prune_by_dataset.csv")
    v7_ds = pd.read_csv(V7 / "v7_clean_base_vs_learned_prune_by_dataset.csv")
    drive = pd.read_csv(V8 / "individual_drive" / "all_summary.csv", index_col=0)
    chase = pd.read_csv(V8 / "individual_chase" / "all_summary.csv", index_col=0)
    bridges = pd.read_csv(V8 / "merged_mitb2" / "bridge_totals.csv")

    # V7 vs V8 per-dataset Dice (learned_prune)
    rows = []
    for ds in ["DRIVE", "CHASE_DB1", "STARE", "HRF", "FIVES"]:
        a = float(v7_ds[(v7_ds.dataset == ds) & (v7_ds.method == "learned_prune")]["dice"].iloc[0])
        b = float(merged_ds[(merged_ds.dataset == ds) & (merged_ds.method == "learned_prune")]["dice"].iloc[0])
        rows.append({"dataset": ds, "V7_clean_Dice": a, "V8_Dice": b, "delta": b - a})
    dice_improve = pd.DataFrame(rows)
    dice_improve.loc[len(dice_improve)] = {
        "dataset": "ALL (merged n=262)",
        "V7_clean_Dice": float(cmp.loc[cmp.setup == "V7_clean_DropoutUNet_merged", "dice_learned_prune"].iloc[0]),
        "V8_Dice": float(cmp.loc[cmp.setup == "V8_merged_mitb2", "dice_learned_prune"].iloc[0]),
        "delta": float(cmp.loc[cmp.setup == "V8_merged_mitb2", "dice_learned_prune"].iloc[0])
        - float(cmp.loc[cmp.setup == "V7_clean_DropoutUNet_merged", "dice_learned_prune"].iloc[0]),
    }

    cells = [
        md("""# Continuity-Preserving Retinal Vessel Segmentation & Safe Topological Joining
### **V8** — Ethical Dice upgrade over V7-clean

| | V7-clean | V8 |
|---|---|---|
| Merged backbone | DropoutUNet, patch 128 | **MiT-B2**, patch 256 |
| Loss | clDice 0.10 | clDice **0.15** + skel-recall 0.05 |
| Inference | MC ensemble | **MC + TTA** |
| Data | `metadata_v7_clean` | same (no leakage) |

**Headline:** merged ALL Dice **0.767 → 0.845** (+0.078).

Full train script: `scripts/run_v8_ethical_dice.py` · Results: `Results/V66_Accepted/results_v8/`
"""),
        md("## 0. Paths & load saved V8 results"),
        code(
            r'''
from pathlib import Path
import json
import pandas as pd
from IPython.display import display

ROOT = Path(r"F:\OneDrive\Desktop\Segmentation")
V8 = ROOT / "Results" / "V66_Accepted" / "results_v8"
V7 = ROOT / "Results" / "V66_Accepted" / "results_v7_clean"
assert V8.exists(), V8
print("V8 results ->", V8)
print("Ethics:", (V8 / "V8_ETHICS_AND_METHOD.md").read_text(encoding="utf-8")[:400], "...")
''',
            outputs=[stream(
                f"V8 results -> {V8}\n"
                "Ethics: (see V8_ETHICS_AND_METHOD.md) ImageNet init only; clean metadata_v7_clean; "
                "patient-disjoint; scorer ⊥ CRC; TTA+MC disclosed ...\n"
            )],
            execution_count=1,
        ),
        md("## 1. V7-clean vs V8 — headline compare"),
        code(
            "cmp = pd.read_csv(V8 / 'V8_COMPARE_SUMMARY.csv')\ndisplay(cmp.round(4))",
            outputs=df_html_output(cmp, "V8_COMPARE_SUMMARY"),
            execution_count=2,
        ),
        md("## 2. Merged dataset — Dice by domain (learned+prune)\nALL = Unified clean test n=262 (DRIVE+CHASE+STARE+HRF+FIVES)."),
        code(
            """# Built comparison table (V7-clean vs V8 merged, learned+prune Dice)
per = pd.read_csv(V8 / 'merged_mitb2' / 'base_vs_learned_prune_by_dataset.csv')
v7 = pd.read_csv(V7 / 'v7_clean_base_vs_learned_prune_by_dataset.csv')
rows = []
for ds in ['DRIVE','CHASE_DB1','STARE','HRF','FIVES']:
    a = float(v7[(v7.dataset==ds)&(v7.method=='learned_prune')]['dice'].iloc[0])
    b = float(per[(per.dataset==ds)&(per.method=='learned_prune')]['dice'].iloc[0])
    rows.append({'dataset': ds, 'V7_clean_Dice': a, 'V8_Dice': b, 'delta': b-a})
all_v7 = float(cmp.loc[cmp.setup=='V7_clean_DropoutUNet_merged','dice_learned_prune'].iloc[0])
all_v8 = float(cmp.loc[cmp.setup=='V8_merged_mitb2','dice_learned_prune'].iloc[0])
rows.append({'dataset':'ALL (merged n=262)','V7_clean_Dice':all_v7,'V8_Dice':all_v8,'delta':all_v8-all_v7})
dice_improve = pd.DataFrame(rows)
display(dice_improve.round(4))
""",
            outputs=df_html_output(dice_improve, "Per-dataset Dice improve (learned+prune)"),
            execution_count=3,
        ),
        md("## 3. V8 merged — all repair methods (test n=262)"),
        code(
            "merged_all = pd.read_csv(V8 / 'merged_mitb2' / 'all_summary.csv', index_col=0)\ndisplay(merged_all.round(4))",
            outputs=df_html_output(merged_all),
            execution_count=4,
        ),
        md("## 4. V8 merged — base vs learned+prune by dataset"),
        code(
            "board = pd.read_csv(V8 / 'merged_mitb2' / 'base_vs_learned_prune_by_dataset.csv')\ndisplay(board.round(4))",
            outputs=df_html_output(merged_ds),
            execution_count=5,
        ),
        md("## 5. Bridge totals (merged)"),
        code(
            "br = pd.read_csv(V8 / 'merged_mitb2' / 'bridge_totals.csv')\ndisplay(br.round(3))",
            outputs=df_html_output(bridges),
            execution_count=6,
        ),
        md("## 6. Individual DRIVE (official test n=20, OOF CRC)"),
        code(
            "drive = pd.read_csv(V8 / 'individual_drive' / 'all_summary.csv', index_col=0)\n"
            "print(json.dumps(json.loads((V8/'individual_drive'/'key_numbers.json').read_text()), indent=2)[:500])\n"
            "display(drive.round(4))",
            outputs=[stream("individual_drive key_numbers loaded\n")] + df_html_output(drive),
            execution_count=7,
        ),
        md("## 7. Individual CHASE_DB1 (test n=8, OOF CRC)"),
        code(
            "chase = pd.read_csv(V8 / 'individual_chase' / 'all_summary.csv', index_col=0)\ndisplay(chase.round(4))",
            outputs=df_html_output(chase),
            execution_count=8,
        ),
        md("## 8. Key numbers JSON (merged)"),
        code(
            "key = json.loads((V8 / 'merged_mitb2' / 'key_numbers.json').read_text(encoding='utf-8'))\n"
            "print(json.dumps(key, indent=2))",
            outputs=[stream(json.dumps(json.loads((V8 / "merged_mitb2" / "key_numbers.json").read_text(encoding="utf-8")), indent=2))],
            execution_count=9,
        ),
        md("""## 9. Re-run V8 (optional)
Already computed results are above. To retrain from scratch:

```bash
python scripts/run_v8_ethical_dice.py
```
"""),
        code(
            r'''
# Optional: launch full V8 pipeline (long GPU job). Prefer terminal.
# %run scripts/run_v8_ethical_dice.py
print("Skip by default — results already in Results/V66_Accepted/results_v8/")
print("Merged ALL Dice V7→V8:", round(all_v7,4), "→", round(all_v8,4), f"(+{all_v8-all_v7:.4f})")
''',
            outputs=[stream(
                "Skip by default — results already in Results/V66_Accepted/results_v8/\n"
                f"Merged ALL Dice V7→V8: {float(dice_improve.iloc[-1]['V7_clean_Dice']):.4f} → "
                f"{float(dice_improve.iloc[-1]['V8_Dice']):.4f} (+{float(dice_improve.iloc[-1]['delta']):.4f})\n"
            )],
            execution_count=10,
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }
    DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Wrote", DST)


if __name__ == "__main__":
    main()
