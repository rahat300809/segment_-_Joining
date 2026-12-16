"""Paired statistics for per-image results (review section 3.2).

* two-sided Wilcoxon signed-rank tests only (the report mixed one- and two-sided);
* Holm-Bonferroni correction within each family of comparisons;
* effect sizes: Hodges-Lehmann median difference with a bootstrap 95% CI,
  and r = Z / sqrt(n);
* the smallest attainable exact p-value is reported, so "p = 0.00012 with
  n = 14" is read correctly as "every image moved the same way";
* a linear mixed model (image nested in dataset) for cross-dataset claims.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def hodges_lehmann(d: np.ndarray) -> float:
    d = np.asarray(d, float)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def bootstrap_ci(d: np.ndarray, stat=hodges_lehmann, n_boot: int = 5000, level: float = 0.95, seed: int = 0):
    """BCa bootstrap CI; falls back to the percentile interval when BCa is degenerate
    (e.g. most per-image differences are exactly zero)."""
    import warnings

    d = np.asarray(d, float)
    if len(d) < 3:
        return (np.nan, np.nan)
    f = lambda x, axis=-1: np.apply_along_axis(stat, axis, x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in ("BCa", "percentile"):
            res = stats.bootstrap((d,), f, n_resamples=n_boot, confidence_level=level, method=method,
                                  random_state=seed, vectorized=True)
            lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
            if np.isfinite(lo) and np.isfinite(hi):
                return lo, hi
    return lo, hi


def min_exact_wilcoxon_p(n: int) -> float:
    return 2.0 / 2 ** n


def paired_test(a: Sequence[float], b: Sequence[float], n_boot: int = 5000, seed: int = 0) -> Dict[str, float]:
    """Compare method B with method A on the same images: d = b - a."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = b[ok] - a[ok]
    n = len(d)
    out = {"n": n, "mean_a": float(np.mean(a[ok])), "mean_b": float(np.mean(b[ok])),
           "mean_diff": float(np.mean(d)) if n else np.nan, "hl_diff": hodges_lehmann(d) if n else np.nan,
           "n_improved": int(np.sum(d > 0)), "n_worse": int(np.sum(d < 0)), "n_tied": int(np.sum(d == 0)),
           "min_attainable_p": min_exact_wilcoxon_p(n) if n else np.nan}
    lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed) if n >= 3 and np.ptp(d) > 0 else (np.nan, np.nan)
    out["hl_ci_low"], out["hl_ci_high"] = lo, hi
    if n >= 1 and np.any(d != 0):
        res = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox")
        out["p_two_sided"] = float(res.pvalue)
        z = stats.norm.isf(res.pvalue / 2) * np.sign(np.median(d))
        out["effect_r"] = float(z / np.sqrt(max(np.sum(d != 0), 1)))
    else:
        out["p_two_sided"], out["effect_r"] = 1.0, 0.0
    return out


def holm(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def comparison_table(df: pd.DataFrame, reference: str, methods: Sequence[str], metrics: Sequence[str],
                     id_col: str = "image", method_col: str = "method", n_boot: int = 5000) -> pd.DataFrame:
    """Long per-image results -> one row per (metric, method vs reference), Holm within each metric."""
    rows = []
    wide = df.pivot_table(index=id_col, columns=method_col, values=list(metrics))
    for m in metrics:
        fam = []
        for meth in methods:
            r = paired_test(wide[(m, reference)], wide[(m, meth)], n_boot=n_boot)
            r.update({"metric": m, "reference": reference, "method": meth})
            fam.append(r)
        adj = holm([r["p_two_sided"] for r in fam])
        for r, pa in zip(fam, adj):
            r["p_holm"] = float(pa)
        rows += fam
    cols = ["metric", "reference", "method", "n", "mean_a", "mean_b", "mean_diff", "hl_diff", "hl_ci_low",
            "hl_ci_high", "effect_r", "n_improved", "n_worse", "n_tied", "p_two_sided", "p_holm", "min_attainable_p"]
    return pd.DataFrame(rows)[cols]


def mixed_model(df: pd.DataFrame, metric: str, reference: str, method: str, id_col: str = "image",
                method_col: str = "method", group_col: str = "dataset") -> Dict[str, float]:
    """Per-image difference (method - reference) ~ 1 with a random intercept per dataset."""
    import statsmodels.formula.api as smf

    w = df.pivot_table(index=[group_col, id_col], columns=method_col, values=metric).reset_index()
    w["diff"] = w[method] - w[reference]
    w = w.dropna(subset=["diff"])
    if w[group_col].nunique() < 2:
        raise ValueError("need at least two datasets for the mixed model")
    if w["diff"].abs().sum() == 0:
        return {"metric": metric, "method": method, "estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p": 1.0,
                "n_images": len(w), "n_datasets": int(w[group_col].nunique())}
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # boundary fits (zero between-dataset variance) are expected with 2 datasets
        fit = smf.mixedlm("diff ~ 1", w, groups=w[group_col]).fit(reml=True)
    lo, hi = fit.conf_int().loc["Intercept"]
    return {"metric": metric, "method": method, "estimate": float(fit.params["Intercept"]),
            "ci_low": float(lo), "ci_high": float(hi), "p": float(fit.pvalues["Intercept"]), "n_images": len(w),
            "n_datasets": int(w[group_col].nunique())}


def _lower_is_better(metric: str) -> bool:
    m = metric.lower()
    return "error" in m or m in ("path_too_long", "path_missing", "hd95", "assd")


def friedman_nemenyi(df: pd.DataFrame, metric: str, methods: Optional[Sequence[str]] = None, id_col: str = "image",
                     method_col: str = "method", higher_is_better: Optional[bool] = None,
                     alpha: float = 0.05) -> Dict[str, object]:
    """Friedman test over images + Nemenyi critical difference.

    Returns {"ranks": Series (mean rank per method, 1 = best), "cd": critical difference, "n": images,
    "k": methods, "statistic", "p_value", "nemenyi_p": DataFrame of pairwise p-values (or None)}.
    Images with a missing value for any listed method are dropped. ``higher_is_better`` defaults to
    False for metrics whose name contains "error".
    """
    if higher_is_better is None:
        higher_is_better = not _lower_is_better(metric)
    wide = df.pivot_table(index=id_col, columns=method_col, values=metric)
    if methods is not None:
        wide = wide[[m for m in methods if m in wide.columns]]
    wide = wide.dropna()
    n, k = wide.shape
    if k < 2 or n < 2:
        return {"ranks": pd.Series(np.nan, index=wide.columns), "cd": float("nan"), "n": n, "k": k,
                "statistic": float("nan"), "p_value": float("nan"), "nemenyi_p": None}
    vals = -wide.to_numpy() if higher_is_better else wide.to_numpy()
    ranks = np.apply_along_axis(stats.rankdata, 1, vals)  # ties get average ranks
    mean_rank = pd.Series(ranks.mean(0), index=wide.columns)
    try:
        q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    except Exception:  # very old scipy: Demsar's table for alpha = 0.05
        q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}.get(k, 3.164 + 0.05 * (k - 10))
    cd = float(q * np.sqrt(k * (k + 1) / (6.0 * n)))
    stat = p = float("nan")
    if k >= 3 and np.ptp(vals, axis=1).max() > 0:
        chi = 12.0 * n / (k * (k + 1)) * (np.sum(mean_rank.to_numpy() ** 2) - k * (k + 1) ** 2 / 4.0)
        stat, p = float(chi), float(stats.chi2.sf(chi, k - 1))
    pairwise = None
    try:
        zs = np.abs(mean_rank.to_numpy()[:, None] - mean_rank.to_numpy()[None, :]) / np.sqrt(k * (k + 1) / (6.0 * n))
        pv = np.clip(stats.studentized_range.sf(zs * np.sqrt(2), k, np.inf), 0, 1)
        pairwise = pd.DataFrame(pv, index=mean_rank.index, columns=mean_rank.index)
    except Exception:
        pass
    return {"ranks": mean_rank.sort_values(), "cd": cd, "n": int(n), "k": int(k), "statistic": stat,
            "p_value": p, "nemenyi_p": pairwise, "higher_is_better": bool(higher_is_better)}
