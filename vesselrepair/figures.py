"""Matplotlib figures of the paper. Every ``fig_*`` function returns a ``matplotlib.figure.Figure``;
``save(fig, path)`` writes ``<path>.pdf`` and ``<path>.png``.

Inputs follow the notebook:

* ``items``  list of {"record": Record, "masks": dict, "title": str}; ``masks`` comes from
  ``benchmark.run_image(..., return_masks=True)`` (method name -> bool mask, plus ``"_bridges"``: the
  accepted learned bridges with path / label / score);
* per-image result tables (``drive_df``), paired-test tables (``comparison_table``), candidate
  tables (``ImageCandidates.table``).

Colours: label "true" green, "unverifiable" orange, "false" red.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABEL_COLOURS = {"true": "#2ca02c", "unverifiable": "#ff7f0e", "false": "#d62728"}
PALETTE = plt.get_cmap("tab10").colors


# ------------------------------------------------------------------ basics
def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.constrained_layout.use": True,
    })


def save(fig, path, formats: Sequence[str] = ("pdf", "png")) -> List[Path]:
    """Write ``path.pdf`` and ``path.png`` (a given .pdf/.png suffix is replaced). Returns the written files."""
    path = Path(path)
    if path.suffix.lower() in (".pdf", ".png", ".svg"):
        path = path.with_suffix("")
    path.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in formats:
        f = path.with_name(path.name + "." + ext)
        fig.savefig(f)
        out.append(f)
    return out


def _label(m: str) -> str:
    from .benchmark import METHOD_LABELS

    return METHOD_LABELS.get(m, m)


def _fig(nrows=1, ncols=1, w=3.4, h=3.0, **kw):
    fig, ax = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), **kw)
    return fig, ax


def _empty(ax, msg="no data"):
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, color="gray")
    ax.set_axis_off()


def _mask_rgb(rgb: np.ndarray) -> np.ndarray:
    return rgb if rgb.dtype == np.uint8 else np.clip(rgb, 0, 255).astype(np.uint8)


def _overlay(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """White = correct vessel, red = false positive, blue = missed vessel."""
    pred, truth = pred.astype(bool) & valid, truth.astype(bool) & valid
    out = np.zeros(pred.shape + (3,), np.float32)
    out[pred & truth] = (1, 1, 1)
    out[pred & ~truth] = (0.9, 0.1, 0.1)
    out[~pred & truth] = (0.2, 0.4, 1.0)
    return out


def _crop_box(mask: np.ndarray, size: int = 80):
    """A square window of ``size`` px centred on the centre of mass of ``mask`` (or the image centre)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (h // 2, w // 2)
    size = min(size, h, w)
    y0 = int(np.clip(cy - size // 2, 0, h - size)); x0 = int(np.clip(cx - size // 2, 0, w - size))
    return y0, y0 + size, x0, x0 + size


# ------------------------------------------------------------- qualitative
def fig_qualitative(items, method: str = "learned_prune", zoom: int = 96):
    """Per image: fundus | ground truth | backbone errors | method errors | zoom on the repaired region."""
    items = list(items)
    if not items:
        fig, ax = _fig(); _empty(ax); return fig
    fig, axes = _fig(len(items), 5, w=2.6, h=2.6, squeeze=False)
    for r, it in enumerate(items):
        rec, masks = it["record"], it["masks"]
        base = masks.get("base")
        mm = masks.get(method, base)
        change = (mm & ~base) if (mm is not None and base is not None) else np.zeros(rec.truth.shape, bool)
        y0, y1, x0, x1 = _crop_box(change & rec.valid, zoom)
        panels = [("Fundus", _mask_rgb(rec.rgb)), ("Ground truth", rec.truth.astype(float)),
                  ("Backbone", _overlay(base, rec.truth, rec.valid)),
                  (_label(method), _overlay(mm, rec.truth, rec.valid)),
                  ("Zoom: " + _label(method), _overlay(mm, rec.truth, rec.valid)[y0:y1, x0:x1])]
        for c, (title, im) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_title(f"{it.get('title', rec.name)}: {title}" if c == 0 else title, fontsize=8)
        axes[r, 3].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="yellow", lw=1))
    fig.suptitle("white = correct, red = false positive, blue = missed", fontsize=8)
    return fig


def fig_bridge_gallery(items, n_true: int = 8, n_unverifiable: int = 2, n_false: int = 2, window: int = 48):
    """Close-ups of accepted bridges (path in colour on the green channel): correct ones, then the failures."""
    pool: Dict[str, list] = {"true": [], "unverifiable": [], "false": []}
    for it in items:
        for b in it["masks"].get("_bridges", []):
            if b["label"] in pool:
                pool[b["label"]].append((it, b))
    want = {"true": n_true, "unverifiable": n_unverifiable, "false": n_false}
    chosen = []
    for lab in ("true", "unverifiable", "false"):
        lst = sorted(pool[lab], key=lambda t: -(t[1]["score"] if np.isfinite(t[1]["score"]) else -1))
        step = max(len(lst) // max(want[lab], 1), 1)
        chosen += [(lab, it, b) for it, b in lst[::step][: want[lab]]]
    if not chosen:
        fig, ax = _fig(); _empty(ax, "no accepted bridges"); return fig
    ncol = min(6, len(chosen)); nrow = int(np.ceil(len(chosen) / ncol))
    fig, axes = _fig(nrow, ncol, w=2.0, h=2.1, squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, (lab, it, b) in zip(axes.ravel(), chosen):
        rec, p = it["record"], b["path"]
        h, w = rec.truth.shape
        cy, cx = int(p[:, 0].mean()), int(p[:, 1].mean())
        y0 = int(np.clip(cy - window // 2, 0, max(h - window, 0))); x0 = int(np.clip(cx - window // 2, 0, max(w - window, 0)))
        sl = (slice(y0, y0 + window), slice(x0, x0 + window))
        ax.set_axis_on()
        ax.imshow(_mask_rgb(rec.rgb)[sl][..., 1], cmap="gray", interpolation="nearest")
        ax.contour(rec.truth[sl].astype(float), levels=[0.5], colors="cyan", linewidths=0.5)
        ax.plot(p[:, 1] - x0, p[:, 0] - y0, "-", color=LABEL_COLOURS[lab], lw=1.6)
        ax.set_xlim(0, window); ax.set_ylim(window, 0)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        sc = b["score"]
        ax.set_title(f"{lab}" + (f"  s={sc:.2f}" if np.isfinite(sc) else ""), fontsize=8, color=LABEL_COLOURS[lab])
    fig.suptitle("accepted bridges (cyan = ground truth outline)", fontsize=8)
    return fig


def fig_uncertainty(record, maps: Dict[str, np.ndarray], threshold: float):
    """Fundus | probability | MC variance / mutual information | errors of the thresholded map."""
    pred = maps["mean"] >= threshold
    unc = maps.get("mi", maps.get("variance"))
    fig, axes = _fig(1, 4, w=2.8, h=2.8)
    axes[0].imshow(_mask_rgb(record.rgb)); axes[0].set_title("Fundus")
    im = axes[1].imshow(maps["mean"], cmap="magma", vmin=0, vmax=1); axes[1].set_title("Mean probability")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    if unc is not None and np.any(unc > 0):
        im = axes[2].imshow(unc, cmap="viridis", vmin=0, vmax=np.percentile(unc[record.valid], 99.5) if record.valid.any() else None)
        fig.colorbar(im, ax=axes[2], fraction=0.046)
    axes[2].set_title("Epistemic uncertainty (MI)")
    axes[3].imshow(_overlay(pred, record.truth, record.valid)); axes[3].set_title(f"Errors at t={threshold:.2f}")
    for a in axes:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    return fig


# ------------------------------------------------------------------ curves
def fig_pixel_curves(groups: Dict[str, dict], max_pixels: int = 400_000, seed: int = 0):
    """Pooled pixel ROC and precision-recall curves per group (valid pixels only) + the operating point."""
    from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score, average_precision_score

    rng = np.random.default_rng(seed)
    fig, (a1, a2) = _fig(1, 2, w=3.6, h=3.3)
    for i, (name, g) in enumerate(groups.items()):
        p = np.concatenate([x[v] for x, v in zip(g["prob"], g["valid"])])
        t = np.concatenate([x[v] for x, v in zip(g["truth"], g["valid"])]).astype(bool)
        if len(p) > max_pixels:
            sel = rng.choice(len(p), max_pixels, replace=False); p, t = p[sel], t[sel]
        if not (t.any() and (~t).any()):
            continue
        fpr, tpr, _ = roc_curve(t, p); pr, rc, _ = precision_recall_curve(t, p)
        c = PALETTE[i % 10]
        a1.plot(fpr, tpr, color=c, lw=1.2, label=f"{name} (AUC {roc_auc_score(t, p):.3f})")
        a2.plot(rc, pr, color=c, lw=1.2, label=f"{name} (AP {average_precision_score(t, p):.3f})")
        th = g.get("threshold")
        if th is not None:
            pos = p >= th
            tp = (pos & t).sum(); a1.plot((pos & ~t).sum() / max((~t).sum(), 1), tp / max(t.sum(), 1), "o", color=c, ms=4)
            a2.plot(tp / max(t.sum(), 1), tp / max(pos.sum(), 1), "o", color=c, ms=4)
    a1.plot([0, 1], [0, 1], ":", color="gray"); a1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    for a in (a1, a2):
        if a.get_legend_handles_labels()[0]:
            a.legend(loc="lower right" if a is a1 else "lower left")
    return fig


def fig_bridge_pr(curves: pd.DataFrame, op: Optional[Dict[str, dict]] = None):
    """Bridge recall (x) vs precision (y) for each method's score sweep; dots = the methods' operating points."""
    fig, (a1, a2) = _fig(1, 2, w=3.8, h=3.3)
    for i, (name, c) in enumerate(curves.groupby("method", sort=False)):
        c = c.sort_values("recall")
        a1.plot(c["recall"], c["precision_lenient"], color=PALETTE[i % 10], lw=1.3, label=name)
        a2.plot(c["recall"], c["precision_strict"], color=PALETTE[i % 10], lw=1.3, label=name)
    names = list(curves["method"].unique())
    for k, v in (op or {}).items():
        c = PALETTE[names.index(k) % 10] if k in names else "k"
        a1.plot(v["recall"], v["precision_verified"], "o", color=c, mec="k", ms=6)
        a2.plot(v["recall"], v["precision_strict"], "o", color=c, mec="k", ms=6)
    a1.set(xlabel="Recall of reference gaps", ylabel="Precision (true / (true + false))", title="Verified bridges", xlim=(0, 1.02), ylim=(0, 1.02))
    a2.set(xlabel="Recall of reference gaps", ylabel="Precision (true / all bridges)", title="Strict (unverifiable = wrong)", xlim=(0, 1.02), ylim=(0, 1.02))
    a1.legend(loc="lower left")
    return fig


def fig_risk_coverage(curves: pd.DataFrame, points: Optional[Sequence[dict]] = None):
    """Recall (coverage) vs false merges per image (risk) along each method's score sweep; markers = chosen budgets."""
    fig, ax = _fig(1, 1, w=4.6, h=3.4)
    for i, (name, c) in enumerate(curves.groupby("method", sort=False)):
        x = c["false_per_image"] if "false_per_image" in c else c["false_merges"] / max(float(c.get("n_images", pd.Series([1])).iloc[0]), 1)
        o = np.argsort(x.to_numpy())
        ax.plot(x.to_numpy()[o], c["recall"].to_numpy()[o], color=PALETTE[i % 10], lw=1.3, label=name)
    for p in points or []:
        ax.plot(p["false_per_image"], p["recall"], "*", color="k", ms=9)
        ax.annotate(p.get("label", ""), (p["false_per_image"], p["recall"]), textcoords="offset points", xytext=(5, -8), fontsize=7)
    ax.set(xlabel="False merges per image", ylabel="Recall of reference gaps", title="Risk-coverage")
    ax.legend(loc="lower right")
    return fig


# ----------------------------------------------------------- method comparison
def fig_metric_panels(df: pd.DataFrame, metrics: Sequence[str], methods: Sequence[str]):
    """One panel per metric: per-image values per method (box + jittered points), the mean as a diamond."""
    methods = [m for m in methods if m in set(df["method"])]
    fig, axes = _fig(1, len(metrics), w=3.6, h=3.4, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, met in zip(axes[0], metrics):
        data = [df.loc[df["method"] == m, met].dropna().to_numpy() for m in methods]
        ax.boxplot(data, showfliers=False, widths=0.55, medianprops={"color": "k"})
        for j, d in enumerate(data, start=1):
            ax.plot(j + rng.uniform(-0.15, 0.15, len(d)), d, ".", color=PALETTE[(j - 1) % 10], ms=3, alpha=0.6)
            if len(d):
                ax.plot(j, d.mean(), "D", color="k", ms=4)
        ax.set_xticks(range(1, len(methods) + 1)); ax.set_xticklabels([_label(m) for m in methods], rotation=60, ha="right", fontsize=7)
        ax.set_title(met)
    return fig


def fig_forest(stats_df: pd.DataFrame, metrics: Sequence[str], methods: Sequence[str]):
    """Hodges-Lehmann median difference (method - reference) with its bootstrap 95% CI, one panel per metric."""
    methods = [m for m in methods if m in set(stats_df["method"])]
    fig, axes = _fig(1, len(metrics), w=3.4, h=0.32 * max(len(methods), 3) + 1.2, squeeze=False, sharey=True)
    for ax, met in zip(axes[0], metrics):
        d = stats_df[stats_df["metric"] == met].set_index("method").reindex(methods)
        y = np.arange(len(methods))[::-1]
        sig = (d["p_holm"] < 0.05).to_numpy() if "p_holm" in d else np.zeros(len(d), bool)
        ax.errorbar(d["hl_diff"], y, xerr=[(d["hl_diff"] - d["hl_ci_low"]).clip(lower=0), (d["hl_ci_high"] - d["hl_diff"]).clip(lower=0)],
                    fmt="none", ecolor="gray", capsize=2)
        ax.scatter(d["hl_diff"], y, c=np.where(sig, "#d62728", "#1f77b4"), zorder=3, s=18)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels([_label(m) for m in methods]); ax.set_title(met)
        ax.set_xlabel("median difference vs reference")
    return fig


def fig_critical_difference(df: pd.DataFrame, metric: str, methods: Sequence[str], alpha: float = 0.05):
    """Critical-difference diagram: mean ranks (1 = best, left) on an axis; a thick bar below the axis joins
    methods whose ranks differ by less than the Nemenyi critical difference (not separable)."""
    from .stats import friedman_nemenyi

    res = friedman_nemenyi(df, metric, list(methods), alpha=alpha)
    ranks, cd, k = res["ranks"], res["cd"], res["k"]
    half = int(np.ceil(k / 2)) if k else 1
    fig, ax = _fig(1, 1, w=7.4, h=0.2 * max(half, 3) + 2.2)
    if k < 2 or not np.isfinite(cd):
        _empty(ax, "not enough methods / images"); return fig
    pad = max(3.2, 0.5 * k)
    ax.set_xlim(1 - pad, k + pad); ax.set_xticks(range(1, k + 1)); ax.grid(False)
    for sp in ("left", "top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_yticks([]); ax.set_xlabel("mean rank (1 = best)")
    step = 0.11
    r = ranks.to_numpy()
    cliques, last_j = [], -1
    for i in range(k):  # maximal runs of methods within CD of each other
        j = i
        while j + 1 < k and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and j > last_j:
            cliques.append((r[i], r[j])); last_j = j
    base = 0.04 + 0.035 * len(cliques)
    ax.spines["bottom"].set_position(("data", 0))
    ax.set_ylim(-0.12, base + step * half + 0.2)
    for n, (lo_r, hi_r) in enumerate(cliques):
        ax.plot([lo_r - 0.04, hi_r + 0.04], [0.03 + 0.035 * n] * 2, "k-", lw=3, solid_capstyle="round")
    for i, (m, rk) in enumerate(ranks.items()):  # sorted best -> worst
        left = i < half
        j = i if left else k - 1 - i
        y = base + 0.05 + step * j
        edge = 1 - 0.25 if left else k + 0.25
        ax.plot([rk, rk, edge], [0, y, y], color="gray", lw=0.7)
        ax.text(edge + (-0.1 if left else 0.1), y, f"{_label(m)} ({rk:.2f})", ha="right" if left else "left", va="center", fontsize=7)
    top = base + step * half + 0.12
    ax.plot([1, 1 + cd], [top, top], "k-", lw=1.8)
    ax.text(1 + cd / 2, top + 0.03, f"CD = {cd:.2f}", ha="center", fontsize=7)
    p = res["p_value"]
    ax.set_title(f"{metric}: Friedman p = {p:.3g}, n = {res['n']} images" if np.isfinite(p) else f"{metric}: n = {res['n']} images", fontsize=9)
    return fig


def fig_paired(df: pd.DataFrame, metric: str, a: str, b: str):
    """Per-image paired values of two methods (lines) and the histogram of the differences b - a."""
    w = df.pivot_table(index="image", columns="method", values=metric)
    fig, (a1, a2) = _fig(1, 2, w=3.6, h=3.3)
    if a not in w or b not in w:
        _empty(a1); _empty(a2); return fig
    w = w[[a, b]].dropna()
    for _, r in w.iterrows():
        a1.plot([0, 1], [r[a], r[b]], "-o", color="gray", alpha=0.5, ms=3, lw=0.8)
    a1.plot([0, 1], [w[a].mean(), w[b].mean()], "-D", color="#d62728", lw=2, ms=5)
    a1.set_xticks([0, 1]); a1.set_xticklabels([_label(a), _label(b)]); a1.set_ylabel(metric); a1.set_xlim(-0.2, 1.2)
    d = (w[b] - w[a]).to_numpy()
    a2.hist(d, bins=min(max(len(d) // 2, 5), 20), color="#1f77b4", alpha=0.8)
    a2.axvline(0, color="k", lw=0.8); a2.axvline(np.median(d), color="#d62728", lw=1.5, label=f"median {np.median(d):.3g}")
    a2.set(xlabel=f"{metric}: {_label(b)} - {_label(a)}", ylabel="images"); a2.legend()
    return fig


# ----------------------------------------------------------------- scorer
def fig_reliability(score: np.ndarray, is_true: np.ndarray, n_bins: int = 10):
    """Calibration of the scorer: mean score vs observed fraction of true bridges (quantile bins) + score histogram."""
    s = np.asarray(score, float); y = np.asarray(is_true, bool)
    ok = np.isfinite(s); s, y = s[ok], y[ok]
    fig, (a1, a2) = _fig(1, 2, w=3.4, h=3.3)
    if len(s) < 5:
        _empty(a1); _empty(a2); return fig
    edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.digitize(s, edges[1:-1]), 0, len(edges) - 2)
    xs = [s[idx == i].mean() for i in range(len(edges) - 1) if (idx == i).any()]
    ys = [y[idx == i].mean() for i in range(len(edges) - 1) if (idx == i).any()]
    a1.plot([0, 1], [0, 1], ":", color="gray"); a1.plot(xs, ys, "-o", color="#1f77b4")
    a1.set(xlabel="Mean predicted score", ylabel="Observed fraction of true bridges", title="Reliability", xlim=(0, 1), ylim=(0, 1))
    a2.hist([s[y], s[~y]], bins=20, range=(0, 1), color=[LABEL_COLOURS["true"], "#7f7f7f"], label=["true", "other"], stacked=True)
    a2.set(xlabel="Score", ylabel="candidates", title="Score distribution"); a2.legend()
    return fig


def fig_importance(imp: pd.DataFrame, top: int = 15):
    """Permutation importance (drop in AUC) of the most important features, coloured by feature group."""
    d = imp.dropna(subset=["importance"]).head(top).iloc[::-1]
    fig, ax = _fig(1, 1, w=4.6, h=0.26 * max(len(d), 4) + 1.2)
    if d.empty:
        _empty(ax); return fig
    groups = list(dict.fromkeys(imp["group"])) if "group" in imp else []
    cols = [PALETTE[groups.index(g) % 10] if g in groups else "gray" for g in d.get("group", [])] or "gray"
    ax.barh(d["feature"], d["importance"], xerr=d.get("std"), color=cols, ecolor="gray")
    ax.set_xlabel("drop in AUC when shuffled")
    if groups:
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=PALETTE[i % 10]) for i in range(len(groups))], labels=groups, loc="lower right", fontsize=7)
    return fig


def fig_ablation(ablation: pd.DataFrame):
    """Test AUC without each feature group (bars) and its change relative to all features."""
    d = ablation.copy()
    fig, ax = _fig(1, 1, w=4.6, h=0.3 * max(len(d), 4) + 1.2)
    y = np.arange(len(d))[::-1]
    ax.barh(y, d["auc"], xerr=d.get("auc_sd"), color=["#7f7f7f"] + [PALETTE[0]] * (len(d) - 1), ecolor="gray")
    for yy, (_, r) in zip(y, d.iterrows()):
        if r["group"] != d["group"].iloc[0]:
            ax.text(r["auc"] + 0.002, yy, f"{r['delta_auc']:+.3f}", va="center", fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels([("without " + g) if i else g for i, g in enumerate(d["group"])])
    lo = np.nanmin(d["auc"]) if len(d) else 0.5
    ax.set_xlim(max(0.5, lo - 0.05), min(1.0, np.nanmax(d["auc"]) + 0.03)); ax.set_xlabel("ROC-AUC, true bridge vs rest (test candidates)")
    return fig


def fig_recall_by_gap(ics: Sequence, lam: float, bins: Sequence[float] = (0, 3, 6, 9, 12, 15, 20, 30)):
    """By gap length (DRIVE-equivalent px): share of true candidates the scorer accepts at ``lam`` (recall) and
    share of false candidates it accepts (false-merge rate)."""
    tabs = [ic.table for ic in ics if len(ic.table) and "score" in ic.table and "label" in ic.table]
    fig, ax = _fig(1, 1, w=4.6, h=3.3)
    if not tabs:
        _empty(ax); return fig
    t = pd.concat(tabs, ignore_index=True)
    t["bin"] = pd.cut(t["distance"], list(bins), include_lowest=True)
    rows = []
    for b, g in t.groupby("bin", observed=True):
        tr, fa = g[g["label"] == "true"], g[g["label"] == "false"]
        rows.append({"bin": str(b), "n_true": len(tr), "n_false": len(fa),
                     "recall": (tr["score"] >= lam).mean() if len(tr) else np.nan,
                     "fpr": (fa["score"] >= lam).mean() if len(fa) else np.nan})
    r = pd.DataFrame(rows); x = np.arange(len(r))
    ax.bar(x - 0.2, r["recall"], 0.4, color=LABEL_COLOURS["true"], label="true candidates accepted")
    ax.bar(x + 0.2, r["fpr"], 0.4, color=LABEL_COLOURS["false"], label="false candidates accepted")
    ax.set_xticks(x); ax.set_xticklabels([f"{s}\n(n={a}/{b})" for s, a, b in zip(r["bin"], r["n_true"], r["n_false"])], fontsize=6)
    ax.set(xlabel="gap length (DRIVE-equivalent px; n true / n false)", ylabel="share accepted", ylim=(0, 1.05), title=f"Acceptance at threshold {lam:.2f}")
    ax.legend(fontsize=7)
    return fig


def fig_bland_altman(df: pd.DataFrame, col: str, method: str, truth_col: str):
    """Bland-Altman plot of a biomarker measured on ``method``'s mask vs the ground truth."""
    from .biomarkers import bland_altman

    d = df[df["method"] == method]
    x, y = d[col].to_numpy(float), d[truth_col].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    fig, ax = _fig(1, 1, w=4.0, h=3.4)
    if ok.sum() < 2:
        _empty(ax); return fig
    x, y = x[ok], y[ok]
    ba = bland_altman(x, y)
    ax.plot((x + y) / 2, x - y, "o", color="#1f77b4", ms=4)
    ax.axhline(ba["bias"], color="k"); ax.axhline(ba["loa_low"], color="gray", ls="--"); ax.axhline(ba["loa_high"], color="gray", ls="--")
    ax.set(xlabel="mean of method and ground truth", ylabel="method - ground truth",
           title=f"{col.replace('bio_', '')}: bias {ba['bias']:.3g}, LoA [{ba['loa_low']:.3g}, {ba['loa_high']:.3g}]")
    return fig


def fig_cross_dataset(df: pd.DataFrame, metrics: Sequence[str], methods: Sequence[str]):
    """Mean +- s.e.m. per dataset and method, one panel per metric."""
    methods = [m for m in methods if m in set(df["method"])]
    datasets = list(dict.fromkeys(df["dataset"]))
    fig, axes = _fig(1, len(metrics), w=3.8, h=3.3, squeeze=False)
    width = 0.8 / max(len(methods), 1)
    for ax, met in zip(axes[0], metrics):
        for j, m in enumerate(methods):
            mu, se = [], []
            for ds in datasets:
                v = df[(df["dataset"] == ds) & (df["method"] == m)][met].dropna()
                mu.append(v.mean() if len(v) else np.nan); se.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
            ax.bar(np.arange(len(datasets)) + (j - (len(methods) - 1) / 2) * width, mu, width, yerr=se, color=PALETTE[j % 10], label=_label(m), ecolor="gray")
        ax.set_xticks(range(len(datasets))); ax.set_xticklabels(datasets, rotation=20, ha="right", fontsize=7); ax.set_title(met)
    axes[0][0].legend(fontsize=6)
    return fig

