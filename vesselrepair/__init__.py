"""vesselrepair: topology-preserving retinal vessel segmentation and safe gap repair.

Revised pipeline that addresses the Q1 review of the original notebook
(Segmantation.ipynb). The notebook is kept unchanged for provenance; this
package is the code the paper should be run from.

Modules
-------
data        dataset loaders with official splits, native-resolution evaluation
models      U-Net / Dropout U-Net (checkpoint-compatible with the notebook)
losses      masked BCE+Dice, soft clDice, Skeleton Recall
train       training loop with inner validation and threshold selection
uncertainty MC dropout, test-time augmentation, deep ensembles
topology    skeletons, endpoints, components, Betti numbers
metrics     pixel, topology (clDice, Betti-0/1, CAL, path connectivity) metrics
candidates  gap candidates (endpoint-endpoint and endpoint-segment), bridge paths
features    per-candidate evidence (probability, uncertainty, path, orientation, width)
rules       the original five-gate rule set, kept as the "Rules-5G" baseline
scorer      learned gap scorer + synthetic-gap training data
conformal   conformal risk control / Learn-then-Test acceptance thresholds
repair      rendering accepted bridges and baseline repair methods
joining_eval reference gaps, true-join definition, bridge precision/recall
stats       two-sided tests, Holm correction, Hodges-Lehmann, bootstrap CIs
biomarkers  fractal dimension, tortuosity, density, branch points, ICC, Bland-Altman
preprocess  CLAHE (shared by training and inference)
benchmark   all repair methods on one image, METHOD_ORDER / METHOD_LABELS, bridge_totals
figures     matplotlib figures of the paper (``from vesselrepair import figures as F``)

0.4: tip-anchored bridges (``CandidateConfig(path="tip")`` default), lengths in DRIVE-equivalent
pixels (scaled by the field of view), conformal risk = false merges only, cross-fitted scorer scores,
patch / CLAHE / AMP / MC-dropout-threshold training, FOV-matched cross-dataset inference
(``data.scale_to_match``), new baselines (tip_prob, hysteresis, prune_only, learned_prune).
"""

__version__ = "0.4.0"
