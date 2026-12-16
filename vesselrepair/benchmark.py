"""Run every repair method on one image and evaluate it the same way.

Methods (review sections 5.7 and M4):
  base            thresholded prediction, no repair
  closing_r{r}    morphological closing
  naive_d{d}      all endpoint-endpoint straight bridges up to d px (the notebook's baseline)
  rules_5g        the report's five gates, on notebook-style straight candidates
  geodesic_prob   uncut geodesic bridges accepted on bottleneck probability alone
  tip_prob        TIP-ANCHORED bridges (the proposed candidate type) accepted on gap probability alone
  hysteresis      hysteresis thresholding of the probability map (grows thin vessels, no bridging)
  prune_only      base segmentation with small fragments removed
  learned         tip-anchored bridges, learned scorer, threshold from conformal calibration
  learned_prune   learned + removal of small fragments after bridging

``pr_sweep`` gives bridge precision / recall over each method's main parameter,
so methods are compared at matched operating points, not at one setting each.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import repair as R
from .biomarkers import biomarkers
from .joining_eval import evaluate_bridges
from .metrics import all_metrics
from .rules import rules_5g, rules_5g_score
from .scorer import CandidateConfig, GapScorer, ImageCandidates, build_image_candidates

NOTEBOOK_CANDIDATES = CandidateConfig(path="straight", endpoint_to_segment=False, one_per_pair=False, dedupe_eps=5.0,
                                      isolated_endpoints=False)


METHOD_ORDER = ["base", "closing_r2", "naive_d12", "rules_5g", "geodesic_prob", "tip_prob", "hysteresis",
                "prune_only", "learned", "learned_prune"]
METHOD_LABELS = {
    "base": "Backbone (no repair)",
    "closing_r2": "Closing r=2",
    "naive_d12": "Naive bridging d<=12",
    "rules_5g": "Rules-5G",
    "geodesic_prob": "Geodesic + probability",
    "tip_prob": "Tip-anchored + probability",
    "hysteresis": "Hysteresis threshold",
    "prune_only": "Prune only",
    "learned": "Learned (risk-controlled)",
    "learned_prune": "Learned + prune",
}


@dataclass
class MethodSettings:
    closing_radius: int = 2
    naive_distance: float = 12.0
    geodesic_min_prob: float = 0.20
    tip_prob_threshold: float = 0.30  # on the mean probability of the gap pixels
    hysteresis_delta: float = 0.15  # low threshold = backbone threshold - delta
    prune_area: float = 10.0  # px at DRIVE scale; fragments below this area are removed (prune_only, learned_prune)
    learned_threshold: float = 0.5
    with_paths: bool = True
    with_biomarkers: bool = True
    with_betti_matching: bool = False


def _eval(mask, ic: ImageCandidates, truth, valid, prob, settings) -> Dict[str, float]:
    m = all_metrics(mask, truth, valid, prob, with_paths=settings.with_paths,
                    with_betti_matching=settings.with_betti_matching)
    if settings.with_biomarkers:
        m.update({f"bio_{k}": v for k, v in biomarkers(mask, valid).items()})
    return m


def run_image(record, maps: Dict[str, np.ndarray], threshold: float, scorer: Optional[GapScorer],
              settings: MethodSettings = MethodSettings(), cand_cfg: CandidateConfig = CandidateConfig(),
              return_masks: bool = False):
    """Returns ``(rows, ics)`` or, with ``return_masks=True``, ``(rows, ics, masks)``.

    rows   one dict of metrics per method;  ics = {"ours", "notebook", "geodesic"} ImageCandidates (the
    candidate tables carry the scores used for PR sweeps);  masks = {method: bool mask} plus
    ``masks["_bridges"]``: the accepted learned bridges as dicts (path, label, score, cid).
    """
    truth, valid, prob = record.truth, record.valid, maps["mean"]
    ours = build_image_candidates(record.name, record.rgb, valid, maps, threshold, cand_cfg, truth)
    nb = build_image_candidates(record.name, record.rgb, valid, maps, threshold, NOTEBOOK_CANDIDATES, truth)
    geo = ours if cand_cfg.path == "geodesic" else \
        build_image_candidates(record.name, record.rgb, valid, maps, threshold, replace(cand_cfg, path="geodesic"), truth)
    ctx = ours.ctx
    prune_px = R.scaled_area(valid, settings.prune_area)
    rows, masks = [], {}

    def add(method, mask, bridges=None, ic=None):
        r = {"image": record.name, "dataset": record.dataset, "method": method, "threshold": threshold}
        r.update(_eval(mask, ic or ours, truth, valid, prob, settings))
        if bridges is not None:
            r.update({f"bridge_{k}": v for k, v in evaluate_bridges(bridges, (ic or ours).labels, ours.ref_gaps).items()})
        rows.append(r)
        if return_masks:
            masks[method] = np.asarray(mask, bool).copy()

    add("base", ctx.binary)
    add(f"closing_r{settings.closing_radius}", R.morphological_closing(ctx.binary, valid, settings.closing_radius))

    nt = nb.table
    if len(nt):
        naive_sc = np.where(nt["distance"] <= settings.naive_distance, 1.0, -1.0)
        br = R.accept(nb.cands, naive_sc, 0.0, skip_redundant=False, n_comp=ctx.n_comp)
        add(f"naive_d{int(settings.naive_distance)}", R.render(nb.ctx, br, width="none"), br, nb)
        r5 = rules_5g(nt, threshold).astype(float) * 2 - 1
        br = R.accept(nb.cands, r5, 0.0, skip_redundant=False, n_comp=ctx.n_comp)
        add("rules_5g", R.render(nb.ctx, br, width="none"), br, nb)
    else:
        for m in (f"naive_d{int(settings.naive_distance)}", "rules_5g"):
            add(m, ctx.binary, [], nb)

    gt_ = geo.table
    if len(gt_):
        br = R.accept(geo.cands, gt_["gap_min_prob"].to_numpy(), settings.geodesic_min_prob, n_comp=ctx.n_comp)
        add("geodesic_prob", R.render(geo.ctx, br), br, geo)
    else:
        add("geodesic_prob", ctx.binary, [], geo)

    ot = ours.table
    if len(ot):
        br = R.accept(ours.cands, ot["gap_mean_prob"].to_numpy(), settings.tip_prob_threshold, n_comp=ctx.n_comp)
        add("tip_prob", R.render(ctx, br), br)
    else:
        add("tip_prob", ctx.binary, [])

    low = max(threshold - settings.hysteresis_delta, 0.05)
    add("hysteresis", R.hysteresis_mask(prob, valid, threshold, low))
    add("prune_only", R.prune_small(ctx.binary, prune_px))

    if scorer is not None:
        if len(ot):
            sc = scorer.score(ot)
            ot["score"] = sc
            br = R.accept(ours.cands, sc, settings.learned_threshold, n_comp=ctx.n_comp)
            joined = R.render(ctx, br)
        else:
            br, sc, joined = [], np.zeros(0), ctx.binary
        add("learned", joined, br)
        add("learned_prune", R.prune_small(joined, prune_px), br)
        if return_masks:
            score_of = {int(c): float(v) for c, v in zip(ot["cid"], sc)} if len(ot) else {}
            masks["_bridges"] = [{"path": np.asarray(c.path), "cid": c.cid, "score": score_of.get(c.cid, np.nan),
                                  "label": (ours.labels or {}).get(c.cid, "unknown")} for c in br]

    # tables for precision-recall sweeps
    if len(nt):
        nt["score_naive"] = -nt["distance"]
        nt["score_rules5g"] = rules_5g_score(nt, threshold)
    if len(ot):
        ot["score_tip_prob"] = ot["gap_mean_prob"]
    if len(gt_):
        gt_["score_geodesic_prob"] = gt_["gap_min_prob"]
    ics = {"ours": ours, "notebook": nb, "geodesic": geo}
    return (rows, ics, masks) if return_masks else (rows, ics)


def bridge_totals(df: pd.DataFrame, method_col: str = "method") -> pd.DataFrame:
    """Bridge counts summed over images, one row per method that bridges.

    precision_verified = true / (true + false)      (unverifiable bridges ignored)
    precision_strict   = true / all bridges         (unverifiable counted as wrong)
    recall             = repaired reference gaps / reference gaps
    """
    cols = [c for c in df.columns if c.startswith("bridge_")]
    if not cols:
        return pd.DataFrame()
    d = df.dropna(subset=["bridge_bridges"])
    g = d.groupby(method_col)
    t = g[["bridge_bridges", "bridge_true", "bridge_false", "bridge_unverifiable", "bridge_reference_gaps",
           "bridge_gaps_repaired"]].sum()
    n_img = g["image"].nunique() if "image" in d else g.size()
    out = t.copy()
    out["n_images"] = n_img
    ver = t["bridge_true"] + t["bridge_false"]
    out["precision_verified"] = (t["bridge_true"] / ver.where(ver > 0)).astype(float)
    out["precision_strict"] = (t["bridge_true"] / t["bridge_bridges"].where(t["bridge_bridges"] > 0)).astype(float)
    out["recall"] = (t["bridge_gaps_repaired"] / t["bridge_reference_gaps"].where(t["bridge_reference_gaps"] > 0)).astype(float)
    out["false_per_image"] = t["bridge_false"] / out["n_images"].clip(lower=1)
    out["unverifiable_per_image"] = t["bridge_unverifiable"] / out["n_images"].clip(lower=1)
    order = [m for m in METHOD_ORDER if m in out.index] + [m for m in out.index if m not in METHOD_ORDER]
    return out.loc[order]


def pr_sweep(ics: List[ImageCandidates], score_col: str, grid=None, skip_redundant: bool = True) -> pd.DataFrame:
    """Bridge precision (strict and lenient) and recall over a grid of score thresholds."""
    allsc = np.concatenate([ic.table[score_col].to_numpy() for ic in ics if len(ic.table)]) if ics else np.array([])
    if grid is None:
        grid = np.unique(np.quantile(allsc, np.linspace(0, 1, 50))) if len(allsc) else np.array([0.0])
    out = []
    for t in grid:
        tot = {"true": 0, "false": 0, "unverifiable": 0, "ref": 0, "rep": 0, "bridges": 0}
        for ic in ics:
            if not len(ic.table):
                tot["ref"] += len(ic.ref_gaps or [])
                continue
            br = R.accept(ic.cands, ic.table[score_col].to_numpy(), t, skip_redundant, ic.ctx.n_comp)
            e = evaluate_bridges(br, ic.labels, ic.ref_gaps)
            tot["true"] += e["true"]; tot["false"] += e["false"]; tot["unverifiable"] += e["unverifiable"]
            tot["ref"] += e["reference_gaps"]; tot["rep"] += e["gaps_repaired"]; tot["bridges"] += e["bridges"]
        n = tot["bridges"]
        out.append({"threshold": t, "bridges": n, "false_merges": tot["false"],
                    "false_per_image": tot["false"] / max(len(ics), 1), "n_images": len(ics),
                    "false_merges_strict": tot["false"] + tot["unverifiable"],
                    "precision_strict": tot["true"] / n if n else np.nan,
                    "precision_lenient": tot["true"] / max(tot["true"] + tot["false"], 1) if n else np.nan,
                    "recall": tot["rep"] / tot["ref"] if tot["ref"] else np.nan})
    return pd.DataFrame(out)
