# GLUE metrics plan

Goal: describe ICL class manifolds with GLUE (Chou et al., bioRxiv 2024.02.26.582157 v2, `glue.pdf`), alongside the
existing metrics (Chung 2018 anchor capacity/radius/dimension, Sorscher SNR), for every binary label rule
(LR/PC axes, `xor_task.py`, `rule_tasks.py`).

## Conventions
- **Centering:** all points are centered on the global mean (pooled over classes) before geometry. The existing
  capacity solver already does this. SNR, participation ratio and the LR probe are translation-invariant.
  GLUE is not, so `analysis/glue_metrics.py` centers explicitly.
- **Anchor signs:** center/axis parts come from the unsigned support points (points on the manifold). The literal
  S1.4 reading (center = mean of signed anchors y*x) gives centers ~0 for 2 classes, because the two one-vs-rest
  dichotomies are mirror images. It failed the paper's Fig. S6 check (below). Option `signed=True` keeps it.
- **Paper inconsistencies:** radius and utility use the M3.3/S1 forms (Algorithm 1's versions break
  `capacity = Psi (1 + R^-2) / D`). Alignments are cosines (Algorithm 1).
- **Dichotomies:** one-vs-rest (paper default). For 2 classes this is the actual label split. With 2 classes,
  center alignment is ~-1 by construction (centering), so it is not informative here.
- **Solver:** exact NNLS by default (faster than GPU FISTA at our size, ~0.8 s per position x layer).
- **Uniqueness:** anchors need each class's points linearly independent (paper M3.1). Tiny noise is added when
  possible (`glue_jittered`), then solved exactly. `glue_independent=0` flags non-unique results (N < points).

## Steps
1. **Implement GLUE** (done): `analysis/glue_metrics.py`. Per-position CSVs `geometry/glue_per_icl_example_*` via
   `python -m analysis.geometry --glue --axes ... [--exp_dir ... --out_dir ...]`. Checks in
   `tests/test_glue_metrics.py` and `tests/check_glue_real_data.py`.
2. **Validate** (minimal pass done, `tests/validate_glue.py`, 2026-12-06):
   - GLUE vs simulated capacity: real XOR 0.0151 vs 0.0150, real LR 0.0186 vs 0.0180. Synthetic within the coarse
     integer resolution of N*. Old Chung-2018 capacity is off (real LR 0.070 vs 0.018).
   - Full-rank Gaussian clouds (no jitter, `--parts clouds`): D rises with raw dimension k but compressed
     (k=2..40: D 1.8 -> 3.6, raw PR 2 -> 22) and also rises with radius at fixed k (2.2 -> 8.4). R rises with radius
     but saturates (~16) and is noisy across k. Monotone but not a raw-geometry proxy. Before relying on D/R,
     replicate the paper's exact Fig. S6 setup (Suppl. S2).
   - Paper Fig. S6 setup (`--parts s6`: N=1000, P=2, M=200, points on a D-sphere of radius R, 5 reps): with
     unsigned anchors D tracks raw D at large R (R=2: 2.2/4.9/9.4 for D=2/5/10) and undershoots at small R. R tracks
     raw R with sd ~0.03 (R=0.3..2 -> 0.6..1.7), smaller than R at large D. Both match the paper's text. Its figure
     values are not in the extracted text, so this is a qualitative match. Signed anchors: R 2..15, noisy (fails).
     Global centering changes R by <~20%. GLUE numbers computed before commit 'unsigned anchors' are superseded.
   - Paper correlated clouds (`--parts corr`: R=1, D=4, no centering, 3 reps): center alignment tracks the raw center
     cosine exactly (0.01/0.17/0.64). Capacity falls with center and rises with axis correlation, as in the paper.
     Axis alignment as written in Algorithm 1 (mean per-draw cosine) fails (0.65 -> ~0). Diagnosis: anchors are
     correct (inside their axis spans, and their subspaces reproduce the true principal cosines), but the per-draw
     relative sign of the two axis parts flips, so signed cosines cancel (|cos| 0.29 vs 0.03). Fix (our construction):
     sign-free subspace overlap of the axis parts, active draws only. Tracks raw axis cosine (0.01/0.17/0.65 ->
     0.07/0.18/0.64. 0.07 is a finite-size floor), unaffected by center correlation or centering.
     glue_center_axis_align is disabled (NaN): same per-draw sign problem, never tested with nonzero center-axis
     correlation, not used in the paper's results.
     With our centering, 2-class center alignment is ~-0.95 by construction.
   - Label shuffles: shuffled capacity = 0.020 = Cover limit (2 / (200/2)) for any 200 points, so it is not a
     geometry null. Real labels sit below it (XOR 0.0151, LR 0.0186): pooling flips may put near-duplicate states
     in opposite classes. Check per-flip GLUE before trusting pooled geometry.
3. **XOR:** two-class GLUE (linear, expected low) and per-context GLUE within each sign of PC1 (our construction,
   label it). Mignacco contextual capacity later.
4. **Run** (started 2026-12-06): partner's rule axes (diag 45/135, band pc1/pc2, radial, xor) read from
   their dir, written to `results/<exp>/commonsense_gel427/geometry/` via `slurm/glue_worker.sh` (array of
   axis x labeling layer, `--targets`). Then: on our XOR/rule axes and the partner's baseline (read their dir, write ours). Bootstrap over experiments
   for error bars. Compare with the old metrics and the paper's Table 1.

Open: GLUE code access (paper: "available in the final version", request to the first author).

## Results so far (partner data, gemma3_4b x commonsense, `analysis/glue_compare.py`)
Record layer 33, labeling layers 8-33. Outputs in `results/<exp>/commonsense_gel427/`.
- Linear axes that are learned (LR, PC2, PC4, diag 45/135) lower effective dimension and raise capacity with
  examples. Trailing PCs and the nonlinear rules (band, radial, xor) raise dimension and radius instead. The rule
  axes sit on the same geometric trajectory as trailing PCs of matched accuracy (e.g. band_pc2 0.557 vs PC32 0.553:
  D 75.5 vs 75.7, R 2.26 vs 2.26).
- GLUE vs accuracy (Pearson r over axis x layer x position, LR+PC): capacity 0.79, dimension -0.82, radius -0.55,
  axis alignment -0.59 (paper Table 1, old metrics: 0.83 / -0.87 / -0.78). Units are not independent. No p-values.
- Not yet checked: pooled-flip concern (per-flip GLUE).
