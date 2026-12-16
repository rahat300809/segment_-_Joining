"""Learned gap scorer and its training data (review sections 5.4-5.5 D).

Training rows come from two sources, both built ONLY from training images:

1. real candidates on out-of-fold predictions (see ``train.out_of_fold_predictions``),
   labelled with the true-join rule of ``joining_eval``;
2. synthetic gaps: random cuts (2-15 px) along true vessels in the same
   predictions. Inside a cut the binary mask is removed, the probability is
   scaled by U(0.2, 0.6) and the uncertainty maps by U(1, 3) (thin, faint
   vessels show more MC variance; report section 3). This is a modelling
   assumption: the ablation "synthetic only / real only / both" tests it.

Models: logistic regression (interpretable, standardised, NaN-imputed with a
missing indicator) or histogram gradient boosting (handles NaN natively).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import ndimage

from . import topology as T
from .candidates import Candidate, SegContext, generate_candidates
from .data.datasets import fov_scale
from .features import FEATURE_COLUMNS, FEATURE_GROUPS, features_table
from .joining_eval import GTContext, label_all, reference_gaps


@dataclass
class CandidateConfig:
    """All lengths (``max_dist``, ``min_dist``, ``gt_tol``, ``ref_max_gt_path``) are in DRIVE-equivalent
    pixels and are multiplied by the field-of-view scale of each image (``scale_to_fov``)."""

    max_dist: float = 15.0
    min_dist: float = 2.0
    endpoint_to_segment: bool = True
    dedupe_eps: Optional[float] = None  # notebook used 5.0; see candidates.py
    one_per_pair: bool = True
    path: str = "tip"  # "tip" (tip-anchored, cut at first touch) | "geodesic" | "straight"
    scale_to_fov: bool = True
    isolated_endpoints: bool = True
    true_join_frac: float = 0.8
    gt_tol: float = 2.0
    ref_max_gt_path: float = 20.0


@dataclass
class ImageCandidates:
    name: str
    ctx: SegContext
    cands: List[Candidate]
    table: pd.DataFrame  # features (+ label column if GT available)
    gt: Optional[GTContext] = None
    ref_gaps: Optional[set] = None
    labels: Optional[Dict[int, str]] = None
    scale: float = 1.0


def build_image_candidates(name, rgb, valid, maps, threshold, cfg: CandidateConfig, truth=None) -> ImageCandidates:
    sc = fov_scale(valid) if cfg.scale_to_fov else 1.0
    ctx = SegContext(maps["mean"] >= threshold, valid, maps["mean"], threshold, maps, rgb, cfg.isolated_endpoints, sc)
    cands = generate_candidates(ctx, cfg.max_dist, cfg.min_dist, cfg.endpoint_to_segment, cfg.dedupe_eps,
                                cfg.one_per_pair, cfg.path)
    table = features_table(ctx, cands)
    ic = ImageCandidates(name, ctx, cands, table, scale=sc)
    if truth is not None:
        gt = GTContext(truth, valid, cfg.gt_tol * sc)
        assign, labels = label_all(ctx, gt, cands, cfg.true_join_frac)
        ic.gt, ic.labels = gt, labels
        ic.ref_gaps = reference_gaps(ctx, gt, assign, cfg.max_dist * sc, cfg.ref_max_gt_path * sc)
        if len(table):
            table["label"] = [labels[c] for c in table["cid"]]
            table["y"] = (table["label"] == "true").astype(int)
    table["image"] = name
    return ic


# ------------------------------------------------------------ synthetic gaps
def synthesize_gaps(maps: Dict[str, np.ndarray], threshold: float, truth: np.ndarray, valid: np.ndarray,
                    rng: np.random.Generator, n_cuts: int = 25, length=(2, 15),
                    scale: float = 1.0) -> Dict[str, np.ndarray]:
    """Return perturbed copies of the maps with ``n_cuts`` artificial breaks on true vessels
    (cut lengths in DRIVE-equivalent pixels, multiplied by ``scale``)."""
    binary = (maps["mean"] >= threshold) & valid
    on_true = T.skeleton(binary & truth)
    junc = ndimage.binary_dilation(T.junctions(on_true), iterations=5)
    ys, xs = np.nonzero(on_true & ~junc)
    out = {k: v.copy() for k, v in maps.items()}
    if len(ys) == 0:
        return out
    radius = T.local_radius(binary)
    for i in rng.choice(len(ys), size=min(n_cuts, len(ys)), replace=False):
        y, x = ys[i], xs[i]
        L = rng.uniform(*length) * scale
        r = max(1.0, float(radius[y, x]))
        y0, y1 = max(int(y - L - r - 2), 0), int(y + L + r + 3)
        x0, x1 = max(int(x - L - r - 2), 0), int(x + L + r + 3)
        sk = on_true[y0:y1, x0:x1]
        yy, xx = np.nonzero(sk)
        near = np.hypot(yy + y0 - y, xx + x0 - x) <= L / 2
        seg = np.zeros_like(sk)
        seg[yy[near], xx[near]] = True
        cut = ndimage.binary_dilation(seg, iterations=int(np.ceil(r)) + 1) & binary[y0:y1, x0:x1]
        f = rng.uniform(0.2, 0.6)
        out["mean"][y0:y1, x0:x1][cut] = np.minimum(out["mean"][y0:y1, x0:x1][cut] * f, threshold - 1e-3)
        u = rng.uniform(1.0, 3.0)
        for k in ("variance", "mi", "entropy"):
            if k in out:
                out[k][y0:y1, x0:x1][cut] *= u
    return out


def training_table(records, maps_by_name: Dict[str, Dict[str, np.ndarray]], thr_by_name: Dict[str, float],
                   cfg: CandidateConfig, synthetic_copies: int = 2, use_real: bool = True, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tables = []
    for r in records:
        maps, th = maps_by_name[r.name], thr_by_name[r.name]
        if use_real:
            t = build_image_candidates(r.name, r.rgb, r.valid, maps, th, cfg, r.truth).table
            t["source"] = "real"; tables.append(t)
        for s in range(synthetic_copies):
            m2 = synthesize_gaps(maps, th, r.truth, r.valid, rng, scale=fov_scale(r.valid) if cfg.scale_to_fov else 1.0)
            t = build_image_candidates(f"{r.name}#syn{s}", r.rgb, r.valid, m2, th, cfg, r.truth).table
            t["source"] = "synthetic"; tables.append(t)
    df = pd.concat([t for t in tables if len(t)], ignore_index=True) if tables else pd.DataFrame()
    return df


# ------------------------------------------------------------------- model
class GapScorer:
    def __init__(self, kind: str = "logreg", features: Optional[Sequence[str]] = None, seed: int = 0):
        self.kind, self.features, self.seed = kind, list(features or FEATURE_COLUMNS), seed
        self.model = None
        self.const = None

    def _make(self):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if self.kind == "logreg":
            return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                 LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=self.seed))
        if self.kind == "hgb":
            from sklearn.ensemble import HistGradientBoostingClassifier

            return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                                  random_state=self.seed)
        raise ValueError(self.kind)

    def fit(self, df: pd.DataFrame, label_col: str = "y", drop_unverifiable: bool = True):
        d = df[df["label"] != "unverifiable"] if drop_unverifiable and "label" in df else df
        self.const = None
        if len(d) == 0 or d[label_col].nunique() < 2:  # one class only: constant score (no information)
            self.model, self.const = None, float(d[label_col].mean()) if len(d) else 0.5
            return self
        self.model = self._make().fit(d[self.features].astype(float).to_numpy(), d[label_col].to_numpy())
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros(0)
        if self.model is None:
            return np.full(len(df), getattr(self, "const", None) if getattr(self, "const", None) is not None else 0.5)
        return self.model.predict_proba(df[self.features].astype(float).to_numpy())[:, 1]

    def coefficients(self) -> Optional[pd.Series]:
        if self.kind != "logreg" or self.model is None:
            return None
        lr = self.model[-1]
        names = list(self.features) + [f"missing_{f}" for f in np.asarray(self.features)[self.model[0].indicator_.features_]] \
            if self.model[0].indicator_ is not None else list(self.features)
        return pd.Series(lr.coef_[0], index=names[: len(lr.coef_[0])]).sort_values()

    def save(self, path):
        joblib.dump({"kind": self.kind, "features": self.features, "model": self.model, "seed": self.seed,
                     "const": self.const}, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        s = cls(d["kind"], d["features"], d["seed"]); s.model = d["model"]; s.const = d.get("const")
        return s


# ----------------------------------------------------- cross-fitting and analysis
def _base_image(names: pd.Series) -> pd.Series:
    """'img#syn0' -> 'img': synthetic copies must stay in the same fold as their source image."""
    return names.astype(str).str.split("#").str[0]


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y, bool)
    return float(roc_auc_score(y, s)) if y.any() and (~y).any() else float("nan")


def _ap(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    y = np.asarray(y, bool)
    return float(average_precision_score(y, s)) if y.any() else float("nan")


def cross_fit_scores(df: pd.DataFrame, kind: str = "hgb", k: int = 4, seed: int = 0,
                     features: Optional[Sequence[str]] = None) -> Tuple[pd.DataFrame, GapScorer]:
    """Out-of-fold scores for every row of the training table + the scorer fitted on ALL rows.

    Folds are split BY IMAGE (a real image and its synthetic copies share a fold), so the score of a
    candidate never comes from a model that saw its image. These out-of-fold scores are what the
    acceptance threshold is calibrated on; the returned scorer is what is applied to test images.
    """
    d = df.reset_index(drop=True).copy()
    scorer = GapScorer(kind, features, seed).fit(d)
    if len(d) == 0:
        d["score"] = np.zeros(0)
        return d, scorer
    base = _base_image(d["image"])
    imgs = np.array(sorted(base.unique()))
    k = max(1, min(int(k), len(imgs)))
    rng = np.random.default_rng(seed)
    fold_of = {im: i % k for i, im in enumerate(rng.permutation(imgs))}
    fold = base.map(fold_of).to_numpy()
    score = np.full(len(d), np.nan)
    if k < 2:  # a single image: nothing to hold out
        score[:] = scorer.score(d)
    else:
        for f in range(k):
            te = fold == f
            tr = d[~te]
            tr = tr[tr["label"] != "unverifiable"] if "label" in tr else tr
            if te.sum() == 0:
                continue
            if tr["y"].nunique() < 2:  # one class only: no information, constant score
                score[te] = float(tr["y"].mean()) if len(tr) else 0.5
                continue
            m = GapScorer(kind, features, seed).fit(d[~te])
            score[te] = m.score(d[te])
    d["score"] = score
    return d, scorer


def permutation_importance_table(scorer: GapScorer, df: pd.DataFrame, n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Drop in ROC-AUC (true bridge vs everything else) when one feature is shuffled across the rows of ``df``."""
    rng = np.random.default_rng(seed)
    d = df.reset_index(drop=True)
    y = (d["label"] == "true").to_numpy() if "label" in d else np.zeros(len(d), bool)
    group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    base = _auc(y, scorer.score(d)) if len(d) else float("nan")
    rows = []
    for f in scorer.features:
        drops = []
        if f in d and np.isfinite(base):
            for _ in range(n_repeats):
                p = d.copy()
                p[f] = rng.permutation(p[f].to_numpy())
                drops.append(base - _auc(y, scorer.score(p)))
        rows.append({"feature": f, "group": group_of.get(f, "other"),
                     "importance": float(np.nanmean(drops)) if drops else float("nan"),
                     "std": float(np.nanstd(drops)) if drops else float("nan")})
    return pd.DataFrame(rows).sort_values("importance", ascending=False, na_position="last").reset_index(drop=True)


def group_ablation(folds: Sequence[Tuple[pd.DataFrame, pd.DataFrame]], kind: str = "hgb", seed: int = 0) -> pd.DataFrame:
    """Remove one feature group at a time; refit on each fold's training table, score its test table.

    ``folds`` = [(train_table, test_table), ...]. Reports the mean (over folds) ROC-AUC and average
    precision of "true bridge" vs everything else and the change relative to using all features.
    """
    variants = [("(all features)", list(FEATURE_COLUMNS))]
    variants += [(g, [c for c in FEATURE_COLUMNS if c not in fs]) for g, fs in FEATURE_GROUPS.items()]
    rows = []
    for name, feats in variants:
        aucs, aps = [], []
        for tr, te in folds:
            if len(tr) == 0 or len(te) == 0:
                continue
            use = [c for c in feats if c in tr.columns and c in te.columns]
            if not use or tr[tr["label"] != "unverifiable"]["y"].nunique() < 2:
                continue
            sc = GapScorer(kind, use, seed).fit(tr).score(te)
            y = (te["label"] == "true").to_numpy()
            aucs.append(_auc(y, sc)); aps.append(_ap(y, sc))
        rows.append({"group": name, "n_features": len(feats), "n_folds": len(aucs),
                     "auc": float(np.nanmean(aucs)) if aucs else float("nan"),
                     "auc_sd": float(np.nanstd(aucs)) if aucs else float("nan"),
                     "ap": float(np.nanmean(aps)) if aps else float("nan")})
    out = pd.DataFrame(rows)
    out["delta_auc"] = out["auc"] - out["auc"].iloc[0]
    out["delta_ap"] = out["ap"] - out["ap"].iloc[0]
    return out
