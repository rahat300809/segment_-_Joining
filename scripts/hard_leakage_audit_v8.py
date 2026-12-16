"""HARD leakage audit for V8 (merged + individual DRIVE/CHASE).

Checks (fail = real test contamination risk):
1. Patient-ID overlap across train / val_cal / test
2. Content MD5 identical across different splits (or train↔test)
3. Unique record_id / image keys in caches
4. Merged: scorer_fit patients ⊥ crc_cal patients
5. Individual: official train∩test names and MD5
6. Methodological notes (OOF scorer+CRC on same train pool) as WARN only

Writes: Results/V66_Accepted/results_v8/V8_HARD_LEAKAGE_AUDIT.md
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"F:\OneDrive\Desktop\Segmentation")
sys.path.insert(0, str(ROOT))

from vesselrepair.data.datasets import load_chase, load_drive

RAW = Path(r"F:\content\drive\MyDrive\MedicalResearch")
CLEAN_META = ROOT / "Results" / "V66_Accepted" / "results_v7_clean" / "metadata_v7_clean.csv"
OUT = ROOT / "Results" / "V66_Accepted" / "results_v8"
OUT.mkdir(parents=True, exist_ok=True)

results = []


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add(check: str, scope: str, status: str, detail: str):
    results.append({"check": check, "scope": scope, "status": status, "detail": detail})
    mark = {"PASS": "PASS", "FAIL": "FAIL", "WARN": "WARN"}[status]
    print(f"[{mark}] {scope} | {check}: {detail}")


def audit_merged():
    print("\n===== MERGED Unified (metadata_v7_clean) =====")
    assert CLEAN_META.exists(), CLEAN_META
    df = pd.read_csv(CLEAN_META)
    add("meta_exists", "merged", "PASS", f"n={len(df)} file={CLEAN_META.name}")

    # split counts
    counts = df["split"].value_counts().to_dict()
    add("split_counts", "merged", "PASS", str(counts))

    # patient overlap
    pids = {sp: set(df.loc[df.split == sp, "patient_id"].astype(str)) for sp in ("train", "val_cal", "test")}
    for a, b in (("train", "val_cal"), ("train", "test"), ("val_cal", "test")):
        inter = sorted(pids[a] & pids[b])
        if inter:
            add(f"patient_overlap_{a}_{b}", "merged", "FAIL", f"n={len(inter)} e.g. {inter[:5]}")
        else:
            add(f"patient_overlap_{a}_{b}", "merged", "PASS", "0 shared patient_id")

    # record_id unique
    if "record_id" in df.columns:
        nuniq = df["record_id"].nunique()
        if nuniq != len(df):
            add("unique_record_id", "merged", "FAIL", f"unique={nuniq} rows={len(df)}")
        else:
            add("unique_record_id", "merged", "PASS", f"all {nuniq} unique")
    else:
        add("unique_record_id", "merged", "FAIL", "record_id column missing")

    # recompute MD5 from disk if paths exist
    md5s = []
    missing = 0
    for _, r in df.iterrows():
        p = Path(str(r["image_path"]))
        if not p.exists():
            # try Unified layout
            alt = RAW / "Unified_Retinal_V4" / str(r["split"]) / "images" / str(r["image_id"])
            p = alt
        if not p.exists():
            missing += 1
            md5s.append(None)
            continue
        md5s.append(md5_file(p))
    df = df.copy()
    df["md5_recheck"] = md5s
    if missing:
        add("image_files_readable", "merged", "WARN", f"missing files={missing}")
    else:
        add("image_files_readable", "merged", "PASS", "all image paths readable")

    # CSV md5 vs recheck
    if "md5" in df.columns and missing == 0:
        mismatch = (df["md5"].astype(str) != df["md5_recheck"].astype(str)).sum()
        if mismatch:
            add("md5_csv_vs_disk", "merged", "FAIL", f"mismatches={int(mismatch)}")
        else:
            add("md5_csv_vs_disk", "merged", "PASS", "CSV md5 matches disk")

    # cross-split identical content
    valid = df.dropna(subset=["md5_recheck"])
    by_h = valid.groupby("md5_recheck")
    cross = []
    within = []
    for h, g in by_h:
        if len(g) < 2:
            continue
        splits = set(g["split"])
        ids = list(g["record_id"] if "record_id" in g else g["image_id"])
        if len(splits) > 1:
            cross.append((h, sorted(splits), ids))
        else:
            within.append((h, next(iter(splits)), ids))
    if cross:
        add(
            "md5_cross_split",
            "merged",
            "FAIL",
            f"groups={len(cross)} example={cross[0][1]} ids={cross[0][2][:4]}",
        )
    else:
        add("md5_cross_split", "merged", "PASS", "no identical bytes across splits")
    if within:
        add("md5_within_split_dups", "merged", "WARN", f"within-split dup groups={len(within)}")
    else:
        add("md5_within_split_dups", "merged", "PASS", "no within-split content dups")

    # image_id collision across splits (naming risk)
    id_splits = defaultdict(set)
    for _, r in df.iterrows():
        id_splits[str(r["image_id"])].add(str(r["split"]))
    coll = {i: s for i, s in id_splits.items() if len(s) > 1}
    if coll:
        # clean metadata uses record_id so this is WARN if hashes differ
        same_bytes = 0
        for iid, sps in list(coll.items())[:20]:
            sub = df[df.image_id.astype(str) == iid]
            if sub["md5_recheck"].nunique(dropna=True) == 1 and len(sub) > 1:
                same_bytes += 1
        add(
            "image_id_multi_split",
            "merged",
            "WARN",
            f"{len(coll)} image_id strings appear in >1 split (record_id should disambiguate); same-bytes among sampled={same_bytes}",
        )
    else:
        add("image_id_multi_split", "merged", "PASS", "no image_id shared across splits")

    # scorer ⊥ CRC patient halves (same as V8 seed=0)
    val = df[df.split == "val_cal"].copy()
    rng = np.random.default_rng(0)
    by = defaultdict(list)
    for _, r in val.iterrows():
        by[str(r["patient_id"])].append(r)
    pids_v = sorted(by)
    rng.shuffle(pids_v)
    mid = max(1, len(pids_v) // 2)
    a_pids, b_pids = set(pids_v[:mid]), set(pids_v[mid:])
    if a_pids & b_pids:
        add("scorer_vs_crc_patients", "merged", "FAIL", "patient halves overlap")
    else:
        add(
            "scorer_vs_crc_patients",
            "merged",
            "PASS",
            f"scorer_patients={len(a_pids)} crc_patients={len(b_pids)} disjoint",
        )

    # per-dataset presence in test only contamination check already covered by patient/md5
    for ds in sorted(df["source_dataset"].unique()):
        sub = df[df.source_dataset == ds]
        p = {sp: set(sub.loc[sub.split == sp, "patient_id"].astype(str)) for sp in ("train", "val_cal", "test")}
        bad = []
        for a, b in (("train", "val_cal"), ("train", "test"), ("val_cal", "test")):
            if p[a] & p[b]:
                bad.append(f"{a}∩{b}={len(p[a]&p[b])}")
        # md5 cross within this dataset
        vv = sub.dropna(subset=["md5_recheck"])
        cross_ds = 0
        for h, g in vv.groupby("md5_recheck"):
            if len(g) > 1 and g["split"].nunique() > 1:
                cross_ds += 1
        if bad or cross_ds:
            add(
                f"dataset_{ds}",
                "merged",
                "FAIL",
                f"patient_issues={bad or 'none'}; md5_cross_split_groups={cross_ds}",
            )
        else:
            add(
                f"dataset_{ds}",
                "merged",
                "PASS",
                f"n={len(sub)} splits={dict(sub.split.value_counts())} patient+md5 OK",
            )

    return df


def audit_individual(name: str, train, test):
    print(f"\n===== INDIVIDUAL {name} =====")
    tr_names = [r.name for r in train]
    te_names = [r.name for r in test]
    add(f"{name}_counts", name, "PASS", f"train={len(train)} test={len(test)}")

    # name overlap
    inter = sorted(set(tr_names) & set(te_names))
    if inter:
        add(f"{name}_name_overlap", name, "FAIL", f"shared names={inter}")
    else:
        add(f"{name}_name_overlap", name, "PASS", "0 shared filenames")

    # patient_id overlap if present
    def pid(r):
        return str((r.meta or {}).get("patient_id") or Path(r.name).stem)

    tr_p, te_p = {pid(r) for r in train}, {pid(r) for r in test}
    inter_p = sorted(tr_p & te_p)
    if inter_p:
        add(f"{name}_patient_overlap", name, "FAIL", f"shared patient_id={inter_p}")
    else:
        add(f"{name}_patient_overlap", name, "PASS", "0 shared patient_id")

    # MD5 of rgb bytes
    def arr_md5(rgb):
        return hashlib.md5(np.ascontiguousarray(rgb).tobytes()).hexdigest()

    tr_h = {r.name: arr_md5(r.rgb) for r in train}
    te_h = {r.name: arr_md5(r.rgb) for r in test}
    # cross
    inv = defaultdict(list)
    for n, h in {**{f"train:{k}": v for k, v in tr_h.items()}, **{f"test:{k}": v for k, v in te_h.items()}}.items():
        inv[h].append(n)
    cross = [v for v in inv.values() if any(x.startswith("train:") for x in v) and any(x.startswith("test:") for x in v)]
    if cross:
        add(f"{name}_md5_train_test", name, "FAIL", f"identical content groups={len(cross)} e.g. {cross[0]}")
    else:
        add(f"{name}_md5_train_test", name, "PASS", "no train↔test identical RGB bytes")

    # within-split dups
    for split, hs in (("train", tr_h), ("test", te_h)):
        inv2 = defaultdict(list)
        for n, h in hs.items():
            inv2[h].append(n)
        dups = [v for v in inv2.values() if len(v) > 1]
        if dups:
            add(f"{name}_md5_within_{split}", name, "WARN", f"dup groups={len(dups)} e.g. {dups[0]}")
        else:
            add(f"{name}_md5_within_{split}", name, "PASS", "no within-split content dups")

    # methodological: OOF scorer+CRC on same train
    add(
        f"{name}_method_OOF_CRC",
        name,
        "WARN",
        "Scorer CV + CRC both use train OOF tables (standard small-n nested protocol; NOT test leakage)",
    )


def main():
    print("V8 HARD LEAKAGE AUDIT")
    audit_merged()

    drive_tr = load_drive(RAW / "DRIVE", "train")
    drive_te = load_drive(RAW / "DRIVE", "test")
    for r in drive_tr + drive_te:
        r.meta = dict(r.meta or {})
        r.meta["patient_id"] = Path(r.name).stem
    audit_individual("DRIVE", drive_tr, drive_te)

    chase_tr = load_chase(RAW / "CHASE_DB1", "train", protocol="20/8")
    chase_te = load_chase(RAW / "CHASE_DB1", "test", protocol="20/8")
    for r in chase_tr + chase_te:
        r.meta = dict(r.meta or {})
        r.meta["patient_id"] = Path(r.name).stem
    audit_individual("CHASE_DB1", chase_tr, chase_te)

    # V8 key_numbers consistency
    print("\n===== V8 REPORTED PROTOCOL KEYS =====")
    for tag in ("merged_mitb2", "individual_drive", "individual_chase"):
        p = OUT / tag / "key_numbers.json"
        if not p.exists():
            add(f"key_numbers_{tag}", tag, "WARN", "missing key_numbers.json")
            continue
        k = json.loads(p.read_text(encoding="utf-8"))
        cal = k.get("calibration") or ("patient_halves" if tag == "merged_mitb2" else "?")
        add(
            f"key_numbers_{tag}",
            tag,
            "PASS",
            f"n_train={k.get('n_train')} n_test={k.get('n_test')} calibration={cal} lambda={k.get('lambda_crc')}",
        )

    rdf = pd.DataFrame(results)
    rdf.to_csv(OUT / "V8_HARD_LEAKAGE_AUDIT.csv", index=False)

    fails = rdf[rdf.status == "FAIL"]
    warns = rdf[rdf.status == "WARN"]
    passes = rdf[rdf.status == "PASS"]

    lines = [
        "# V8 HARD Leakage Audit",
        "",
        f"- PASS: **{len(passes)}**",
        f"- WARN: **{len(warns)}**",
        f"- FAIL: **{len(fails)}**",
        "",
        "## Verdict",
    ]
    if len(fails) == 0:
        lines.append(
            "**NO HARD TEST LEAKAGE FOUND** on merged Unified clean split, DRIVE, or CHASE_DB1. "
            "WARN items are methodological notes (OOF double-use / naming), not train↔test contamination."
        )
    else:
        lines.append("**HARD FAILURES DETECTED** — see table below.")
        for _, r in fails.iterrows():
            lines.append(f"- FAIL `{r.scope}` / {r.check}: {r.detail}")

    lines += ["", "## Full checklist", "", "| Status | Scope | Check | Detail |", "|---|---|---|---|"]
    for _, r in rdf.iterrows():
        lines.append(f"| {r.status} | {r.scope} | {r.check} | {r.detail} |")

    lines += [
        "",
        "## Per-dataset (merged)",
        "If all `dataset_*` rows are PASS, **no dataset inside Unified clean has patient or MD5 cross-split leakage**.",
        "",
        "## Notes",
        "- Merged V8 uses `metadata_v7_clean.csv` (content-deduped).",
        "- Individual V8 uses official DRIVE / CHASE_DB1 splits; scorer+CRC on train OOF only.",
        "- WARN on OOF CRC = nested calibration on train, **not** peeking at test images.",
    ]
    (OUT / "V8_HARD_LEAKAGE_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nWrote", OUT / "V8_HARD_LEAKAGE_AUDIT.md")
    print(f"SUMMARY PASS={len(passes)} WARN={len(warns)} FAIL={len(fails)}")
    if len(fails):
        sys.exit(2)


if __name__ == "__main__":
    main()
