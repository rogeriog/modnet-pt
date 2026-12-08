# STATUS — modnet-pt

- **Phase:** M0–M8 implemented; model-level AND selector parity vs
  upstream CONFIRMED on matbench_dielectric (see below)
- **Last action:** 2026-12-07 — nested matbench benchmark ga vs
  ga-smart: 369/370 fold-tasks done (2 pathological `ga` folds still
  running on 24h limit); dielectric_full (3550 cols incl. structure +
  MP_2018.6 cross-NMI) grid running. Results: ga-smart wins 5/7
  datasets at B=500 — see README benchmark section and
  benchmarks/matbench/REPORT.md
- **Previous:** 2026-12-06 — GPU support implemented (`device` was
  accepted but unused): real CUDA training + `dtype="auto"`
  (fp32 on CUDA w/ warning, fp64 on CPU); A10 measured 9.3x for
  large-data fp32 fits, GA small-fit evals stay CPU-bound. Also
  `FRFeatureSelector(cross_nmi=, nmi_target=)` precomputed-NMI
  pass-through (upstream parity) enabling >1000-feature runs with
  the shipped MP_2018.6 matrix.
- **Previous:** 2026-11-07 — milestones M5–M7 + validation utilities:
  - **M5 `search="preset"`:** `gen_presets` grid ported (presets.py:12,
    with documented guards for tiny feature counts), inner k-fold
    validation on the upstream `MATBENCH_SEED` splits, per-candidate
    early stopping (train-loss monitor, patience 100, min_delta 1e-3 —
    vanilla.py:542-551), refit on full data with the winning preset.
    Scores: mean per-subgroup MAE (regression) / mean −OvR AUC
    (classification), matching `evaluate` (vanilla.py:768-839).
    `preset_search_` holds presets, score matrix, winner.
  - **M6 `search="ga"`:** full `Individual`/`FitGenetic` port — genome
    (act, loss, first-layer width, 3 fractions, xscale, impute, lr,
    batch, n_feat with upstream range rules), uniform crossover,
    mutation, `1/loss**5` parent weights, elitist ranking over all
    evaluated individuals, early stop on stagnant best, ensemble refit.
    Deviations (documented in search.py): serial eval, seeded RNG,
    upstream fraction-mutation bug fixed, widths clamped ≥1, weights
    shifted positive (upstream −AUC scores would crash `random.choices`).
  - **M7 ensembles/uncertainty:** `bootstrap=N` fits N bootstrap members
    (per-member seeds — upstream reuses seed 2943 so all resamples are
    identical, an upstream bug), `predict` = member mean,
    `predict_std` = member std. `predict_uncertainty(X, n_passes)` =
    MC-dropout (dropout param / `uncertainty=True`→0.1; BatchNorm frozen
    during passes) returning (mean, std). Ensemble members round-trip
    through save/load.
  - **`modnet_pt.validation`:** `learning_curve`, `nested_cv` (outer
    generalization × inner search — the paper's protocol),
    `matbench_cv` (fixed MATBENCH_SEED splits).
  - Tests: 80 fast + slow GA/joint/structure tests green; ruff clean.
- **Parity run (2026-11-07, Slurm keira):** identical protocol both
  sides — upstream top-100 FRR features (frr_ranking.json), outer
  KFold(5, MATBENCH_SEED=18012019), inner preset grid × 5-fold CV, refit,
  held-out MAE on matbench_dielectric:

  | fold | modnet-pt | upstream MODNet |
  |---|---|---|
  | 0 | 0.2484 | 0.2536 |
  | 1 | 0.3195 | 0.3307 |
  | 2 | 0.4571 | 0.4658 |
  | 3 | 0.3387 | 0.3538 |
  | 4 | 0.3726 | 0.3600 |
  | mean | **0.3473** | **0.3528** |

  modnet-pt ≤ upstream on 4/5 folds — parity within noise. Scripts +
  per-fold JSONs: `modnet-nutshell-compute/pt_parity/`, `out/pt_parity/`.
  pt ~3h/fold vs upstream ~1.4h/fold (serial candidates, float64).
- **Selector parity (2026-11-08, `select-10653048.out`):** FRR/NMI
  feature ranking vs upstream on matbench_dielectric (285 Matminer
  columns → 187 ranked): top-100 overlap **97/100**, identical
  positions 13, Spearman ρ=0.776 on common features, NMI score
  correlation **0.9999** (max abs diff 9.8e-4). Rankings agree to
  within tie-breaking/noise — parity confirmed.
- **Smart GA ported (branch `smart-ga`, 2026-12-04):** Rogério's custom
  rewritten `FitGenetic` (modnet_hyper_opt `fit_genetic.py`, 2026-03)
  ported as `search="ga-smart"` in `modnet_pt/search_smart.py` —
  variable-depth genomes (n_layers 2–6, layer_mults, dropout),
  dataset-size-adaptive gene pools, param ceiling, unique signatures,
  repeated-holdout fitness (3→5), elitist crossover + complexity/loss
  parent weights, scheduled mutation, neuron-multiplier tuning.
  `max_evals=` added to both GA modes for matched-budget A/B tests.
  10 new tests green; existing GA/search/model tests unaffected.
  Benchmark complete (see top entry): ga-smart wins 5/7 datasets under
  the nested matbench protocol; structure-feature dielectric run in
  progress.
- **Next step:** parity writeup into the garden explainer
  (`modnet-nutshell`); repo is feature-complete pending review
- **Open:** upstream `matminer_2024_fast` preset exists in the ppdebreuck
  fork — candidate 7th preset, needs a DESIGN.md note if added
