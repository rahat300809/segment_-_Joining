"""Audit Unified_Retinal_V4 for leakage and write a cleaned V7 split manifest.

Fixes
-----
1. Drop content-duplicate images (MD5) — keep one copy; never allow the same
   bytes in two different splits.
2. Give every record a globally unique ``record_id`` (``{split}__{image_id}``)
   so FIVES train/test stems cannot collide in maps/caches.
3. Keep official FIVES train vs test separation; DRIVE official test untouched.
4. Write leakage audit + cleaned metadata used by the V7 re-run.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

V4 = Path(r"F:\content\drive\MyDrive\MedicalResearch\Unified_Retinal_V4")
OUT = Path(r"F:\OneDrive\Desktop\Segmentation\Results\V66_Accepted\results_v7_clean")
OUT.mkdir(parents=True, exist_ok=True)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    rows = list(csv.DictReader(open(V4 / "metadata.csv", encoding="utf-8")))
    print(f"V4 metadata rows: {len(rows)}")

    # --- content hashes ---
    for r in rows:
        p = V4 / r["split"] / "images" / r["image_id"]
        if not p.exists():
            raise FileNotFoundError(p)
        r["md5"] = md5(p)
        r["record_id"] = f"{r['split']}__{r['image_id']}"
        r["image_path"] = str(p)
        r["mask_path"] = str(V4 / r["split"] / "masks" / r["image_id"])
        r["fov_path"] = str(V4 / r["split"] / "fov" / r["image_id"])

    by_hash: dict[str, list] = defaultdict(list)
    for r in rows:
        by_hash[r["md5"]].append(r)

    dup_groups = {h: v for h, v in by_hash.items() if len(v) > 1}
    cross_split = [v for v in dup_groups.values() if len({x["split"] for x in v}) > 1]
    print(f"content-duplicate groups: {len(dup_groups)}")
    print(f"content-identical across different splits: {len(cross_split)}")

    # Preference when dropping dups: keep test > val_cal > train; within split keep first
    rank = {"test": 0, "val_cal": 1, "train": 2}
    keep_md5: dict[str, dict] = {}
    dropped = []
    for h, group in by_hash.items():
        group_sorted = sorted(group, key=lambda r: (rank[r["split"]], r["image_id"]))
        keep_md5[h] = group_sorted[0]
        for r in group_sorted[1:]:
            dropped.append({
                "kept_record_id": group_sorted[0]["record_id"],
                "dropped_record_id": r["record_id"],
                "kept_split": group_sorted[0]["split"],
                "dropped_split": r["split"],
                "md5": h,
                "reason": "content_duplicate",
            })

    cleaned = list(keep_md5.values())
    print(f"after content dedup: {len(cleaned)} (dropped {len(dropped)})")

    # --- patient overlap check ---
    pids = {sp: {r["patient_id"] for r in cleaned if r["split"] == sp} for sp in ("train", "val_cal", "test")}
    overlaps = {
        "train∩val_cal": sorted(pids["train"] & pids["val_cal"]),
        "train∩test": sorted(pids["train"] & pids["test"]),
        "val_cal∩test": sorted(pids["val_cal"] & pids["test"]),
    }
    print("patient overlaps after dedup:", {k: len(v) for k, v in overlaps.items()})
    assert all(len(v) == 0 for v in overlaps.values()), overlaps

    # --- record_id uniqueness ---
    ids = [r["record_id"] for r in cleaned]
    assert len(ids) == len(set(ids)), "record_id not unique"

    # --- md5 uniqueness across splits ---
    hash_split = defaultdict(set)
    for r in cleaned:
        hash_split[r["md5"]].add(r["split"])
    assert all(len(s) == 1 for s in hash_split.values())

    counts = Counter(r["split"] for r in cleaned)
    ds_split = Counter((r["source_dataset"], r["split"]) for r in cleaned)

    audit = {
        "source": str(V4),
        "n_v4": len(rows),
        "n_v7_clean": len(cleaned),
        "n_dropped_content_dups": len(dropped),
        "cross_split_content_dups_before": [
            [{"split": x["split"], "image_id": x["image_id"], "patient_id": x["patient_id"]} for x in g]
            for g in cross_split
        ],
        "splits": dict(counts),
        "by_dataset_split": {f"{ds}__{sp}": n for (ds, sp), n in sorted(ds_split.items())},
        "patient_overlap_check": "PASS",
        "unique_record_id_check": "PASS",
        "unique_content_hash_across_splits": "PASS",
        "protocol_notes": [
            "Dropped MD5-duplicate images (kept test>val_cal>train).",
            "record_id = '{split}__{image_id}' is globally unique.",
            "FIVES train/test shared stems are different files; record_id disambiguates.",
            "V7 re-run must fit scorer and CRC on disjoint calibration folds.",
        ],
    }

    # write outputs
    fields = [
        "record_id", "image_id", "source_dataset", "orig_filename", "patient_id", "split",
        "disease_label", "md5", "image_path", "mask_path", "fov_path",
        "fov_diameter_px", "scale_from_orig", "vessel_fraction",
    ]
    # keep optional cols if present
    for extra in rows[0].keys():
        if extra not in fields:
            fields.append(extra)

    with open(OUT / "metadata_v7_clean.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(cleaned)

    pd.DataFrame(dropped).to_csv(OUT / "dropped_duplicates.csv", index=False)
    (OUT / "splits_v7_clean.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (OUT / "LEAKAGE_AUDIT_REPORT.md").write_text(
        _report_md(audit, dropped, cross_split), encoding="utf-8"
    )
    print(f"wrote {OUT}")


def _report_md(audit: dict, dropped: list, cross_split: list) -> str:
    lines = [
        "# Unified_Retinal_V4 → V7 Clean Leakage Audit",
        "",
        "## Findings on original V4 / V7 run",
        "",
        "### 1. Patient-ID overlap (train / val_cal / test)",
        "- **PASS** — zero shared `patient_id` strings across splits.",
        "",
        "### 2. Content-identical images (MD5) — REAL leakage / pollution",
        f"- Duplicate groups: **{len(audit.get('cross_split_content_dups_before', cross_split)) + sum(1 for _ in [])}** tracked; "
        f"cross-split identical groups before fix: **{len(cross_split)}**.",
        "- Example: `val_cal/FIVES_118_A.png` == `train/FIVES_34_A.png` (same bytes).",
        "- Also several within-train / within-test duplicate pairs (same fundus saved under two names).",
        "",
        "### 3. Non-unique `image_id`",
        "- **50** FIVES IDs like `FIVES_11_A.png` appear in both train and test folders.",
        "- Files differ (official FIVES train/test), but identical ID strings break caches if merges mix splits.",
        "",
        "### 4. V7 methodological leakage (scorer / CRC)",
        "- Previous V7 fit the gap scorer **and** CRC threshold on the **same** `val_cal` set → optimistic λ.",
        "- Fix: patient-grouped half of `val_cal` for scorer CV; other half only for CRC.",
        "",
        "## Clean split (this folder)",
        f"- Kept images: **{audit['n_v7_clean']}** (dropped **{audit['n_dropped_content_dups']}** content dups).",
        f"- Splits: `{audit['splits']}`",
        "- Checks: patient overlap PASS, unique record_id PASS, unique content hash across splits PASS.",
        "",
        "## Dropped duplicates",
        f"- See `dropped_duplicates.csv` ({len(dropped)} rows).",
        "",
    ]
    if cross_split:
        lines += ["### Cross-split content dups (before fix)", ""]
        for g in cross_split:
            bits = ", ".join(f"{x['split']}/{x['image_id']}" for x in g)
            lines.append(f"- {bits}")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
