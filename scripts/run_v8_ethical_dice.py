"""V8 — Ethical Dice improvements over V7-clean (no leakage, no test peeking).

What changes (all disclosed / standard practice):
1. Stronger backbone: ImageNet-pretrained MiT-B2 TransformerUNet (merged).
2. Soft-clDice weight 0.15 + optional light skeleton-recall.
3. Larger patches (256 for 8 GB VRAM), longer train, domain-balanced sampler.
4. Inference: MC + TTA fusion (``mc_tta_ensemble``).
5. Wider validation threshold grid (already in unified.train_unified_balanced).
6. Individual DRIVE / CHASE: CLAHE + stronger DropoutUNet + same TTA fusion.
7. Same leakage-free protocol as V7-clean:
   - metadata_v7_clean.csv (MD5-deduped)
   - patient-disjoint train / val_cal / test
   - scorer_fit patients ⊥ crc_cal patients

Does NOT: use test labels for training/threshold/CRC, reuse leaky V4 task weights,
          mix train/test IDs, or report optimistic maps from polluted splits.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import os

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vesselrepair.benchmark import METHOD_LABELS, METHOD_ORDER, MethodSettings, bridge_totals, run_image
from vesselrepair.conformal import (
    cal_images_from_table,
    crc_threshold,
    empirical_precision_threshold,
    ltt_threshold,
    pooled_precision_threshold,
    realised,
)
from vesselrepair.data.datasets import Record, _read_binary, _read_rgb, load_chase, load_drive
from vesselrepair.models import build_model
from vesselrepair.scorer import CandidateConfig, build_image_candidates, cross_fit_scores, training_table
from vesselrepair.train import TrainConfig, load_backbone, out_of_fold_predictions, set_seed, train_backbone
from vesselrepair.uncertainty import predict
from vesselrepair.unified import train_unified_balanced

RAW = Path(os.environ.get("VR_DATA", r"F:\content\drive\MyDrive\MedicalResearch"))
DRIVE_ROOT = RAW / "DRIVE"
CHASE_ROOT = RAW / "CHASE_DB1"
CLEAN_META = ROOT / "results" / "splits" / "metadata_v7_clean.csv"
OUT = Path(os.environ.get("V8_OUT", str(ROOT / "results")))
CKPT = Path(os.environ.get("V8_CKPT", str(ROOT / "Checkpoints_v8")))
OUT.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2]
MC = 24
UNCERTAINTY = "mc_tta_ensemble"
SCORER_KIND = "hgb"
ALPHA_FP = 2.0
PRUNE_AREA = 10.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ETHICS = [
    "ImageNet init only (no leaky V4 task weights)",
    "Clean Unified metadata_v7_clean (MD5-deduped, unique record_id)",
    "Patient-disjoint splits; scorer_fit ⊥ crc_cal",
    "Threshold / CRC / scorer never see test labels",
    "TTA + MC disclosed at inference",
]


def cache_key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:8]


def _resolve_unified_path(row, kind: str) -> Path:
    """Prefer local Unified_Retinal_V4 layout; fall back to CSV absolute path."""
    unified = RAW / "Unified_Retinal_V4"
    split = str(row["split"])
    image_id = str(row["image_id"])
    folder = {"image": "images", "mask": "masks", "fov": "fov"}[kind]
    local = unified / split / folder / image_id
    if local.exists():
        return local
    key = {"image": "image_path", "mask": "mask_path", "fov": "fov_path"}[kind]
    return Path(str(row[key]))


def load_clean(split: str) -> list[Record]:
    df = pd.read_csv(CLEAN_META)
    df = df[df["split"] == split]
    recs = []
    for _, r in df.iterrows():
        recs.append(Record(
            name=str(r["record_id"]),
            dataset=str(r["source_dataset"]),
            rgb=_read_rgb(_resolve_unified_path(r, "image")),
            truth=_read_binary(_resolve_unified_path(r, "mask")),
            valid=_read_binary(_resolve_unified_path(r, "fov")),
            meta={
                "patient_id": str(r["patient_id"]),
                "image_id": str(r["image_id"]),
                "split": split,
                "disease": str(r.get("disease_label", "")),
            },
        ))
    return recs


def patient_halves(records: list[Record], seed: int = 0):
    rng = np.random.default_rng(seed)
    by = {}
    for r in records:
        by.setdefault(r.meta.get("patient_id", r.name), []).append(r)
    pids = sorted(by)
    rng.shuffle(pids)
    mid = max(1, len(pids) // 2)
    a = [r for pid in pids[:mid] for r in by[pid]]
    b = [r for pid in pids[mid:] for r in by[pid]]
    if not b:
        b = a[-max(1, len(a) // 3):]
        a = a[:-len(b)]
    return a, b


def assert_leakage(train, val, test):
    def pids(rs):
        return {r.meta.get("patient_id", r.name) for r in rs}

    assert pids(train).isdisjoint(pids(val))
    assert pids(train).isdisjoint(pids(test))
    assert pids(val).isdisjoint(pids(test))
    assert len({r.name for r in train + val + test}) == len(train) + len(val) + len(test)
    print("leakage asserts PASS")


def train_or_load_merged(seed: int, train_recs, val_recs, cfg: TrainConfig, tag: str):
    ck = CKPT / f"{tag}_s{seed}.pth"
    if ck.exists():
        state = torch.load(ck, map_location=DEVICE, weights_only=False)
        c = TrainConfig(**{k: v for k, v in state.get("config", {}).items() if k in TrainConfig.__dataclass_fields__})
        m = build_model(c.model, c.base_channels, c.dropout_rate).to(DEVICE)
        m.load_state_dict(state["model_state_dict"], strict=True)
        m.preprocess = state.get("preprocess", cfg.preprocess)
        print(f"  loaded {ck.name} thr={state['threshold']:.3f}")
        return m, float(state["threshold"])
    cfg = copy.deepcopy(cfg)
    cfg.seed = seed
    t0 = time.time()
    m, th, info = train_unified_balanced(
        train_recs, val_recs, cfg, DEVICE,
        samples_per_epoch=320, val_eval_max=30,
    )
    m.preprocess = cfg.preprocess
    torch.save({
        "model_state_dict": m.state_dict(), "threshold": th, "config": dict(cfg.__dict__),
        "preprocess": cfg.preprocess, "info": info, "seed": seed, "ethics": ETHICS,
    }, ck)
    print(f"  trained seed {seed} in {(time.time()-t0)/60:.1f} min thr={th:.3f} val_dice={info['best_val_dice']:.4f}")
    return m, th


def train_or_load_individual(seed: int, records, cfg: TrainConfig, tag: str):
    out_dir = CKPT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = out_dir / f"backbone_seed{seed}.pth"
    if ck.exists():
        m, th, _ = load_backbone(ck, DEVICE)
        m.preprocess = cfg.preprocess
        print(f"  loaded {ck.name} thr={th:.3f}")
        return m, th
    cfg = copy.deepcopy(cfg)
    cfg.seed = seed
    t0 = time.time()
    m, th = train_backbone(records, cfg, out_dir, DEVICE)
    m.preprocess = cfg.preprocess
    # rewrite checkpoint with preprocess attribute recorded
    state = torch.load(ck, map_location=DEVICE, weights_only=False)
    state["preprocess"] = cfg.preprocess
    torch.save(state, ck)
    print(f"  trained {tag} seed {seed} in {(time.time()-t0)/60:.1f} min thr={th:.3f}")
    return m, th


def predict_maps(records, models, tag: str, protocol: str):
    key = cache_key("v8", protocol, SEEDS, MC, UNCERTAINTY, sorted(r.name for r in records))
    cache = CKPT / f"maps_{protocol}_{tag}_{key}.joblib"
    if cache.exists():
        d = joblib.load(cache)
        print(f"  loaded maps {protocol}/{tag}: {len(d['maps'])}")
        return d["maps"], d["thr"]
    nets = [m for m, _ in models]
    th = float(np.mean([t for _, t in models]))
    maps, thr = {}, {}
    t0 = time.time()
    for i, r in enumerate(records):
        maps[r.name] = predict(UNCERTAINTY, nets, r.rgb, DEVICE, 1.0, MC)
        thr[r.name] = th
        if (i + 1) % 10 == 0 or i + 1 == len(records):
            print(f"  {protocol}/{tag}: {i+1}/{len(records)} ({(time.time()-t0)/60:.1f} min)")
    joblib.dump({"maps": maps, "thr": thr}, cache, compress=1)
    return maps, thr


def calibrate(cal_imgs):
    out = {}
    for a in (1.0, 2.0, 3.0):
        Bb = 5.0 * max(a, 1.0)
        try:
            out[f"crc_{a:g}"] = crc_threshold(cal_imgs, a / Bb, "fp_capped", Bb)
        except ValueError:
            out[f"crc_{a:g}"] = float("inf")
    out["crc"] = out[f"crc_{ALPHA_FP:g}"]
    out["emp95"] = empirical_precision_threshold(cal_imgs, 0.95)
    out["ltt"] = ltt_threshold(cal_imgs, 0.05, 0.1)
    out["pooled"] = pooled_precision_threshold(cal_imgs, 0.05, 0.1)
    return out


def run_repair_eval(protocol: str, train_recs, val_recs, test_recs, models, out_subdir: Path):
    out_subdir.mkdir(parents=True, exist_ok=True)
    scorer_recs, crc_recs = patient_halves(val_recs, seed=0)
    print(f"[{protocol}] scorer_fit={len(scorer_recs)} | crc_cal={len(crc_recs)} | test={len(test_recs)}")
    assert {r.meta.get("patient_id", r.name) for r in scorer_recs}.isdisjoint(
        {r.meta.get("patient_id", r.name) for r in crc_recs}
    )

    maps_sc, thr_sc = predict_maps(scorer_recs, models, "scorer_fit", protocol)
    maps_crc, thr_crc = predict_maps(crc_recs, models, "crc_cal", protocol)
    maps_te, thr_te = predict_maps(test_recs, models, "test", protocol)

    CC = CandidateConfig()
    df = training_table(scorer_recs, maps_sc, thr_sc, CC, synthetic_copies=2, use_real=True, seed=0)
    if "y" not in df.columns and "label" in df.columns:
        df = df.copy()
        df["y"] = (df["label"] == "true").astype(int)
    scored, scorer = cross_fit_scores(df, SCORER_KIND, k=min(4, max(2, len(scorer_recs) // 2)), seed=0)
    y = scored["label"] == "true"
    auc = float(roc_auc_score(y, scored["score"])) if y.any() and (~y).any() else float("nan")
    print(f"[{protocol}] scorer OOF-AUC={auc:.3f}")

    crc_tabs = []
    for r in crc_recs:
        ic = build_image_candidates(r.name, r.rgb, r.valid, maps_crc[r.name], thr_crc[r.name], CC, r.truth)
        t = ic.table
        if len(t):
            t = t.copy()
            t["score"] = scorer.score(t)
            crc_tabs.append(t)
    crc_df = pd.concat(crc_tabs, ignore_index=True) if crc_tabs else pd.DataFrame()
    cal_imgs = cal_images_from_table(crc_df, [r.name for r in crc_recs])
    lams = calibrate(cal_imgs)
    lam = lams["crc"]
    print(f"[{protocol}] CRC λ={lam:.4f}" if np.isfinite(lam) else f"[{protocol}] CRC λ=inf")
    print(f"[{protocol}] realised crc_cal:", realised(cal_imgs, lam))
    scorer.save(out_subdir / "scorer.joblib")

    settings = MethodSettings(learned_threshold=lam, prune_area=PRUNE_AREA, with_paths=True, with_biomarkers=True)
    rows = []
    t0 = time.time()
    for i, r in enumerate(test_recs):
        rr, _ = run_image(r, maps_te[r.name], thr_te[r.name], scorer, settings, CC)
        for x in rr:
            x["split"] = protocol
            x["protocol"] = protocol
        rows += rr
        if (i + 1) % 10 == 0 or i + 1 == len(test_recs):
            print(f"  eval {i+1}/{len(test_recs)} ({(time.time()-t0)/60:.1f} min)")

    df_te = pd.DataFrame(rows)
    df_te.to_csv(out_subdir / "test_per_image_methods.csv", index=False)

    show = ["dice", "cldice", "betti0_error", "path_correct"]
    order = [m for m in METHOD_ORDER if m in set(df_te["method"])]
    sum_all = df_te.groupby("method")[show].mean().reindex(order)
    sum_all.index = [METHOD_LABELS.get(m, m) for m in sum_all.index]
    sum_all.to_csv(out_subdir / "all_summary.csv")
    print(f"\n=== [{protocol}] ALL test ===")
    print(sum_all.round(4).to_string())

    if "dataset" in df_te.columns and df_te["dataset"].nunique() > 1:
        per = df_te.groupby(["dataset", "method"])[show].mean()
        per.to_csv(out_subdir / "per_dataset_summary.csv")
        board = df_te[df_te["method"].isin(["base", "learned_prune"])].groupby(["dataset", "method"])[show].mean()
        board.to_csv(out_subdir / "base_vs_learned_prune_by_dataset.csv")
        print(f"\n=== [{protocol}] base vs learned_prune by dataset ===")
        print(board.round(4).to_string())

    br = bridge_totals(df_te)
    br.to_csv(out_subdir / "bridge_totals.csv")

    key = {
        "protocol": protocol,
        "n_train": len(train_recs),
        "n_val_cal": len(val_recs),
        "n_test": len(test_recs),
        "n_scorer_fit": len(scorer_recs),
        "n_crc_cal": len(crc_recs),
        "scorer_auc": auc,
        "lambda_crc": float(lam) if np.isfinite(lam) else None,
        "uncertainty": UNCERTAINTY,
        "ethics": ETHICS,
        "all_base": sum_all.loc[METHOD_LABELS["base"]].to_dict() if METHOD_LABELS["base"] in sum_all.index else {},
        "all_learned_prune": (
            sum_all.loc[METHOD_LABELS["learned_prune"]].to_dict()
            if METHOD_LABELS["learned_prune"] in sum_all.index else {}
        ),
    }
    (out_subdir / "key_numbers.json").write_text(json.dumps(key, indent=2, default=float), encoding="utf-8")
    return df_te, key


def run_merged(smoke: bool = False):
    print("\n======== V8 MERGED MiT-B2 (clean Unified) ========")
    train = load_clean("train")
    val = load_clean("val_cal")
    test = load_clean("test")
    if smoke:
        # keep domain mix but shrink
        def take(rs, n):
            by = {}
            for r in rs:
                by.setdefault(r.dataset, []).append(r)
            out = []
            for ds in sorted(by):
                out.extend(by[ds][: max(1, n // max(len(by), 1))])
            return out[:n]

        train, val, test = take(train, 40), take(val, 20), take(test, 25)
    print("train", len(train), dict(Counter(r.dataset for r in train)))
    print("val", len(val), dict(Counter(r.dataset for r in val)))
    print("test", len(test), dict(Counter(r.dataset for r in test)))
    assert_leakage(train, val, test)

    cfg = TrainConfig(
        model="transformer_unet",
        base_channels=16,
        dropout_rate=0.2,
        cldice_weight=0.15,
        skel_recall_weight=0.05,
        max_epochs=8 if smoke else 40,
        patience=4 if smoke else 10,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=2,
        patch_size=256,
        augment=True,
        amp=(DEVICE == "cuda"),
        preprocess="none",
    )
    models = []
    for s in SEEDS:
        models.append(train_or_load_merged(s, train, val, cfg, "merged_mitb2"))
    return run_repair_eval("merged_mitb2", train, val, test, models, OUT / "merged_mitb2")


def _patient_id_for_individual(r: Record) -> str:
    # DRIVE/CHASE names already patient-ish; use meta if present else stem
    return str(r.meta.get("patient_id") or Path(r.name).stem)


def run_individual(dataset: str, smoke: bool = False):
    """Official-split individual train (V66-style OOF scorer + CRC; no test leakage)."""
    print(f"\n======== V8 INDIVIDUAL {dataset} (OOF CRC) ========")
    if dataset == "DRIVE":
        train = load_drive(DRIVE_ROOT, "train")
        test = load_drive(DRIVE_ROOT, "test")
        cfg = TrainConfig(
            model="dropout_unet", base_channels=16, dropout_rate=0.2,
            cldice_weight=0.15, skel_recall_weight=0.05,
            max_epochs=10 if smoke else 80, patience=5 if smoke else 12,
            lr=1e-3, weight_decay=1e-4, batch_size=8 if not smoke else 4,
            patch_size=96, steps_per_epoch=40 if smoke else 100,
            augment=True, amp=(DEVICE == "cuda"), preprocess="clahe",
            n_inner_val=2 if smoke else 4, refit_on_all=True,
            threshold_uncertainty="mc_dropout", threshold_mc_samples=8,
            lr_patience=3,
        )
        tag = "individual_drive"
        k_oof = 2 if smoke else 4
    elif dataset == "CHASE_DB1":
        train = load_chase(CHASE_ROOT, "train", protocol="20/8")
        test = load_chase(CHASE_ROOT, "test", protocol="20/8")
        cfg = TrainConfig(
            model="dropout_unet", base_channels=16, dropout_rate=0.2,
            cldice_weight=0.15, skel_recall_weight=0.05,
            max_epochs=10 if smoke else 80, patience=5 if smoke else 12,
            lr=1e-3, weight_decay=1e-4, batch_size=6 if not smoke else 2,
            patch_size=128, steps_per_epoch=40 if smoke else 100,
            augment=True, amp=(DEVICE == "cuda"), preprocess="clahe",
            n_inner_val=2 if smoke else 4, refit_on_all=True,
            threshold_uncertainty="mc_dropout", threshold_mc_samples=8,
            lr_patience=3,
        )
        tag = "individual_chase"
        k_oof = 2 if smoke else 4
    else:
        raise ValueError(dataset)

    for r in train + test:
        r.meta = dict(r.meta or {})
        r.meta["patient_id"] = _patient_id_for_individual(r)

    if smoke:
        train = train[:8]
        test = test[:4]

    print(f"train={len(train)} test={len(test)} (OOF scorer/CRC on train only)")
    assert {r.name for r in train}.isdisjoint({r.name for r in test})

    # Fresh tag folder for OOF protocol (avoid tiny-val CRC failure)
    out_subdir = OUT / tag
    models = [train_or_load_individual(s, train, cfg, f"{tag}_full") for s in SEEDS]

    # OOF maps on train for scorer + CRC (standard small-n protocol; never uses test)
    oof_key = cache_key("v8oof", tag, SEEDS, k_oof, sorted(r.name for r in train))
    oof_cache = CKPT / f"oof_{tag}_{oof_key}.joblib"
    if oof_cache.exists():
        oof = joblib.load(oof_cache)
        oof_maps, oof_thr = oof["maps"], oof["thr"]
        print(f"  loaded OOF maps ({len(oof_maps)})")
    else:
        # One seed for OOF folds (like V66); final test uses full ensemble
        oof_maps, oof_thr = out_of_fold_predictions(
            train, copy.deepcopy(cfg), k=k_oof, device=DEVICE,
            uncertainty="mc_dropout", n_samples=10, log=print,
        )
        joblib.dump({"maps": oof_maps, "thr": oof_thr}, oof_cache, compress=1)

    CC = CandidateConfig()
    df = training_table(train, oof_maps, oof_thr, CC, synthetic_copies=2, use_real=True, seed=0)
    if "y" not in df.columns and "label" in df.columns:
        df = df.copy()
        df["y"] = (df["label"] == "true").astype(int)
    scored, scorer = cross_fit_scores(df, SCORER_KIND, k=min(4, max(2, len(train) // 4)), seed=0)
    y = scored["label"] == "true"
    auc = float(roc_auc_score(y, scored["score"])) if y.any() and (~y).any() else float("nan")
    print(f"[{tag}] OOF scorer AUC={auc:.3f}")

    # Nested CRC: calibrate on OOF scores (train only)
    cal_imgs = cal_images_from_table(scored, [r.name for r in train])
    lams = calibrate(cal_imgs)
    lam = lams["crc"]
    print(f"[{tag}] CRC λ={lam}" if np.isfinite(lam) else f"[{tag}] CRC λ=inf")
    print(f"[{tag}] realised OOF-cal:", realised(cal_imgs, lam))
    out_subdir.mkdir(parents=True, exist_ok=True)
    scorer.save(out_subdir / "scorer.joblib")

    maps_te, thr_te = predict_maps(test, models, "test", tag)
    settings = MethodSettings(learned_threshold=lam, prune_area=PRUNE_AREA, with_paths=True, with_biomarkers=True)
    rows = []
    t0 = time.time()
    for i, r in enumerate(test):
        rr, _ = run_image(r, maps_te[r.name], thr_te[r.name], scorer, settings, CC)
        for x in rr:
            x["split"] = tag
            x["protocol"] = tag
        rows += rr
        if (i + 1) % 5 == 0 or i + 1 == len(test):
            print(f"  eval {i+1}/{len(test)} ({(time.time()-t0)/60:.1f} min)")

    df_te = pd.DataFrame(rows)
    df_te.to_csv(out_subdir / "test_per_image_methods.csv", index=False)
    show = ["dice", "cldice", "betti0_error", "path_correct"]
    order = [m for m in METHOD_ORDER if m in set(df_te["method"])]
    sum_all = df_te.groupby("method")[show].mean().reindex(order)
    sum_all.index = [METHOD_LABELS.get(m, m) for m in sum_all.index]
    sum_all.to_csv(out_subdir / "all_summary.csv")
    print(f"\n=== [{tag}] ALL test ===")
    print(sum_all.round(4).to_string())
    br = bridge_totals(df_te)
    br.to_csv(out_subdir / "bridge_totals.csv")
    key = {
        "protocol": tag,
        "n_train": len(train),
        "n_test": len(test),
        "calibration": "OOF_on_train_only",
        "scorer_auc": auc,
        "lambda_crc": float(lam) if np.isfinite(lam) else None,
        "uncertainty": UNCERTAINTY,
        "ethics": ETHICS + ["Individual CRC/scorer use train OOF only (no test labels)"],
        "all_base": sum_all.loc[METHOD_LABELS["base"]].to_dict() if METHOD_LABELS["base"] in sum_all.index else {},
        "all_learned_prune": (
            sum_all.loc[METHOD_LABELS["learned_prune"]].to_dict()
            if METHOD_LABELS["learned_prune"] in sum_all.index else {}
        ),
    }
    (out_subdir / "key_numbers.json").write_text(json.dumps(key, indent=2, default=float), encoding="utf-8")
    return df_te, key


def write_comparison():
    rows = []
    v7 = ROOT / "results" / "splits" / "key_numbers_v7_clean.json"
    if v7.exists():
        k = json.loads(v7.read_text(encoding="utf-8"))
        rows.append({
            "setup": "V7_clean_DropoutUNet_merged",
            "dice_base": k.get("all_base", {}).get("dice"),
            "dice_learned_prune": k.get("all_learned_prune", {}).get("dice"),
            "betti_base": k.get("all_base", {}).get("betti0_error"),
            "betti_learned_prune": k.get("all_learned_prune", {}).get("betti0_error"),
            "path_learned_prune": k.get("all_learned_prune", {}).get("path_correct"),
        })
    for name in ("merged_mitb2", "individual_drive", "individual_chase"):
        p = OUT / name / "key_numbers.json"
        if not p.exists():
            continue
        k = json.loads(p.read_text(encoding="utf-8"))
        rows.append({
            "setup": f"V8_{name}",
            "dice_base": k.get("all_base", {}).get("dice"),
            "dice_learned_prune": k.get("all_learned_prune", {}).get("dice"),
            "betti_base": k.get("all_base", {}).get("betti0_error"),
            "betti_learned_prune": k.get("all_learned_prune", {}).get("betti0_error"),
            "path_learned_prune": k.get("all_learned_prune", {}).get("path_correct"),
            "n_test": k.get("n_test"),
        })
    # per-dataset merged board if present
    board = OUT / "merged_mitb2" / "base_vs_learned_prune_by_dataset.csv"
    if board.exists():
        pd.read_csv(board).to_csv(OUT / "merged_per_dataset_board.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "V8_COMPARE_SUMMARY.csv", index=False)
    md_table = "```\n" + df.to_string(index=False) + "\n```"
    (OUT / "V8_RESULTS_REPORT.md").write_text(
        "# V8 Ethical Dice Upgrade — Results\n\n"
        "## Ethics (no cheating)\n"
        + "\n".join(f"- {e}" for e in ETHICS)
        + "\n\n## Summary table\n\n"
        + md_table
        + f"\n\nArtifacts: `{OUT}`\n",
        encoding="utf-8",
    )
    print("\n=== V8 COMPARE ===")
    print(df.to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny run for wiring check")
    ap.add_argument("--skip-merged", action="store_true")
    ap.add_argument("--skip-drive", action="store_true")
    ap.add_argument("--skip-chase", action="store_true")
    args = ap.parse_args()

    set_seed(42)
    print(f"device={DEVICE} | smoke={args.smoke}")
    print("ETHICS:", *ETHICS, sep="\n  - ")

    # allow smoke to use 1 seed via local override of SEEDS used in functions
    global SEEDS
    if args.smoke:
        SEEDS = [0]

    if not args.skip_merged:
        run_merged(smoke=args.smoke)
    if not args.skip_drive:
        run_individual("DRIVE", smoke=args.smoke)
    if not args.skip_chase:
        run_individual("CHASE_DB1", smoke=args.smoke)

    write_comparison()
    print("\nDONE ->", OUT)


if __name__ == "__main__":
    main()
