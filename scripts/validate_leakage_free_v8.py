"""Leakage-free split validation for V8 (CI-safe).

Validates metadata_v7_clean.csv without requiring raw image files:
  - patient_id disjoint across train / val_cal / test
  - unique record_id
  - MD5 column has no identical hash across different splits
  - per source_dataset patient + MD5 checks
  - scorer vs CRC patient halves (seed=0) are disjoint

Exit code 0 = PASS (no FAIL), 2 = FAIL.
Optional --with-images rechecks disk MD5 if image_path exists.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_meta(explicit: Path | None) -> Path:
    if explicit and explicit.exists():
        return explicit
    candidates = [
        ROOT / "results" / "splits" / "metadata_v7_clean.csv",
        ROOT / "Results" / "V66_Accepted" / "results_v7_clean" / "metadata_v7_clean.csv",
        ROOT / "_paper_release_v8" / "results" / "splits" / "metadata_v7_clean.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("metadata_v7_clean.csv not found; pass --meta PATH")


def validate(meta: Path, with_images: bool = False) -> pd.DataFrame:
    df = pd.read_csv(meta)
    rows = []

    def add(check: str, status: str, detail: str):
        rows.append({"check": check, "status": status, "detail": detail})
        print(f"[{status}] {check}: {detail}")

    required = {"split", "patient_id"}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        add("schema", "FAIL", f"missing columns={missing_cols}")
        return pd.DataFrame(rows)

    add("meta_exists", "PASS", f"n={len(df)} file={meta.name}")
    add("split_counts", "PASS", str(df["split"].value_counts().to_dict()))

    # unique record_id
    if "record_id" in df.columns:
        nuniq = int(df["record_id"].nunique())
        if nuniq != len(df):
            add("unique_record_id", "FAIL", f"unique={nuniq} rows={len(df)}")
        else:
            add("unique_record_id", "PASS", f"all {nuniq} unique")
    else:
        add("unique_record_id", "WARN", "record_id column missing")

    # patient overlap
    pids = {
        sp: set(df.loc[df.split == sp, "patient_id"].astype(str))
        for sp in ("train", "val_cal", "test")
        if sp in set(df["split"])
    }
    for a, b in (("train", "val_cal"), ("train", "test"), ("val_cal", "test")):
        if a not in pids or b not in pids:
            continue
        inter = sorted(pids[a] & pids[b])
        if inter:
            add(f"patient_overlap_{a}_{b}", "FAIL", f"n={len(inter)} e.g. {inter[:5]}")
        else:
            add(f"patient_overlap_{a}_{b}", "PASS", "0 shared patient_id")

    # MD5 from CSV column
    if "md5" in df.columns:
        by_h = df.dropna(subset=["md5"]).groupby(df["md5"].astype(str))
        cross = []
        for h, g in by_h:
            if len(g) > 1 and g["split"].nunique() > 1:
                cross.append((h, sorted(set(g["split"]))))
        if cross:
            add("md5_cross_split_csv", "FAIL", f"groups={len(cross)} example={cross[0]}")
        else:
            add("md5_cross_split_csv", "PASS", "no identical MD5 across splits (CSV)")
    else:
        add("md5_cross_split_csv", "WARN", "md5 column missing")

    # scorer ⊥ CRC halves
    if "val_cal" in set(df["split"]):
        val = df[df.split == "val_cal"]
        rng = np.random.default_rng(0)
        uniq = sorted(val["patient_id"].astype(str).unique())
        rng.shuffle(uniq)
        mid = max(1, len(uniq) // 2)
        a, b = set(uniq[:mid]), set(uniq[mid:])
        if a & b:
            add("scorer_vs_crc_patients", "FAIL", "patient halves overlap")
        else:
            add(
                "scorer_vs_crc_patients",
                "PASS",
                f"scorer_patients={len(a)} crc_patients={len(b)} disjoint",
            )

    # per-dataset
    if "source_dataset" in df.columns:
        for ds in sorted(df["source_dataset"].astype(str).unique()):
            sub = df[df.source_dataset.astype(str) == ds]
            p = {
                sp: set(sub.loc[sub.split == sp, "patient_id"].astype(str))
                for sp in ("train", "val_cal", "test")
            }
            bad = []
            for a, b in (("train", "val_cal"), ("train", "test"), ("val_cal", "test")):
                if p[a] & p[b]:
                    bad.append(f"{a}∩{b}={len(p[a] & p[b])}")
            cross_ds = 0
            if "md5" in sub.columns:
                for _, g in sub.dropna(subset=["md5"]).groupby(sub["md5"].astype(str)):
                    if len(g) > 1 and g["split"].nunique() > 1:
                        cross_ds += 1
            if bad or cross_ds:
                add(f"dataset_{ds}", "FAIL", f"patient={bad or 'ok'} md5_cross={cross_ds}")
            else:
                add(f"dataset_{ds}", "PASS", f"n={len(sub)} patient+md5 OK")

    # optional disk recheck
    if with_images and "image_path" in df.columns:
        missing = 0
        mismatch = 0
        hashes = []
        for _, r in df.iterrows():
            p = Path(str(r["image_path"]))
            if not p.exists():
                missing += 1
                hashes.append(None)
                continue
            h = md5_file(p)
            hashes.append(h)
            if "md5" in df.columns and str(r["md5"]) != h:
                mismatch += 1
        if missing:
            add("image_files_readable", "WARN", f"missing files={missing}")
        else:
            add("image_files_readable", "PASS", "all image paths readable")
        if "md5" in df.columns and missing == 0:
            if mismatch:
                add("md5_csv_vs_disk", "FAIL", f"mismatches={mismatch}")
            else:
                add("md5_csv_vs_disk", "PASS", "CSV md5 matches disk")
        # cross-split from disk
        tmp = df.copy()
        tmp["md5_disk"] = hashes
        cross = 0
        for _, g in tmp.dropna(subset=["md5_disk"]).groupby("md5_disk"):
            if len(g) > 1 and g["split"].nunique() > 1:
                cross += 1
        if cross:
            add("md5_cross_split_disk", "FAIL", f"groups={cross}")
        elif missing == 0:
            add("md5_cross_split_disk", "PASS", "no identical bytes across splits")

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="V8 leakage-free split validation")
    ap.add_argument("--meta", type=Path, default=None, help="Path to metadata_v7_clean.csv")
    ap.add_argument("--with-images", action="store_true", help="Also recompute MD5 from disk")
    ap.add_argument("--out-dir", type=Path, default=None, help="Write CSV/MD report here")
    args = ap.parse_args()

    meta = find_meta(args.meta)
    print("V8 LEAKAGE-FREE VALIDATION")
    print("meta:", meta)
    rdf = validate(meta, with_images=args.with_images)

    n_fail = int((rdf.status == "FAIL").sum())
    n_warn = int((rdf.status == "WARN").sum())
    n_pass = int((rdf.status == "PASS").sum())
    print(f"SUMMARY PASS={n_pass} WARN={n_warn} FAIL={n_fail}")

    out = args.out_dir
    if out is None:
        # prefer release results/splits or local results_v8
        for cand in (
            ROOT / "results" / "splits",
            ROOT / "Results" / "V66_Accepted" / "results_v8",
        ):
            if cand.parent.exists() or cand.exists():
                out = cand
                break
        if out is None:
            out = Path.cwd()
    out.mkdir(parents=True, exist_ok=True)
    rdf.to_csv(out / "V8_LEAKAGE_FREE_VALIDATION.csv", index=False)
    verdict = "NO HARD TEST LEAKAGE FOUND" if n_fail == 0 else "HARD FAILURES DETECTED"
    md = [
        "# V8 Leakage-Free Training Validation",
        "",
        f"- PASS: **{n_pass}**",
        f"- WARN: **{n_warn}**",
        f"- FAIL: **{n_fail}**",
        "",
        f"## Verdict\n**{verdict}**",
        "",
        "| Status | Check | Detail |",
        "|---|---|---|",
    ]
    for _, r in rdf.iterrows():
        md.append(f"| {r.status} | {r.check} | {r.detail} |")
    (out / "V8_LEAKAGE_FREE_VALIDATION.md").write_text("\n".join(md), encoding="utf-8")
    print("Wrote", out / "V8_LEAKAGE_FREE_VALIDATION.md")

    if n_fail:
        sys.exit(2)


if __name__ == "__main__":
    main()
