# GLUE metrics plan

Goal: describe ICL class manifolds with GLUE (Chou et al., bioRxiv 2024.02.26.582157 v2; `glue.pdf`), alongside the
existing metrics (Chung 2018 anchor capacity/radius/dimension, Sorscher SNR), for every binary label rule
(LR/PC axes, `xor_task.py`, `rule_tasks.py`).

## Conventions
- **Centering:** all points are centred on the global mean (pooled over classes) before geometry. The existing
  capacity solver already does this; SNR, participation ratio and the LR probe are translation-invariant.
  GLUE is not, so `analysis/glue_metrics.py` centres explicitly.
- **Paper inconsistencies:** radius and utility use the M3.3/S1 forms (Algorithm 1's versions break
  `capacity = Psi (1 + R^-2) / D`); alignments are cosines (Algorithm 1).
- **Dichotomies:** one-vs-rest (paper default); for 2 classes this is the actual label split. With 2 classes,
  center alignment is ~-1 by construction (centering), so it is not informative here.
- **Solver:** exact NNLS by default (faster than GPU FISTA at our size, ~0.8 s per position x layer).
- **Uniqueness:** anchors need each class's points linearly independent (paper M3.1). Tiny noise is added when
  possible (`glue_jittered`), then solved exactly; `glue_independent=0` flags non-unique results (N < points).

## Steps
1. **Implement GLUE** (done): `analysis/glue_metrics.py`; per-position CSVs `geometry/glue_per_icl_example_*` via
   `python -m analysis.geometry --glue --axes ... [--exp_dir ... --out_dir ...]`; checks in
   `tests/test_glue_metrics.py` and `tests/check_glue_real_data.py`.
2. **Validate:** capacity identity (in tests); GLUE vs simulated capacity (random projection + SVM, paper Def. 1);
   Gaussian-cloud sanity (paper Fig. S6); label-shuffled nulls (also the context-length control).
3. **XOR:** two-class GLUE (linear; expected low) and per-context GLUE within each sign of PC1 (our construction,
   label it); Mignacco contextual capacity later.
4. **Run** on our XOR/rule axes and the partner's baseline (read their dir, write ours); bootstrap over experiments
   for error bars; compare with the old metrics and the paper's Table 1.

Open: GLUE code access (paper: "available in the final version"; request to the first author).
