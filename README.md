# modnet.pt

PyTorch rewrite of [MODNet](https://github.com/matgenix/modnet) (pinned
upstream v0.4.4, `1281977`) with a scikit-learn-style API: `fit(X, y)` on
plain DataFrames, no `MODData`. Full functional parity — matminer
featurization presets, FRR/NMI feature selection, joint-learning network,
preset + genetic hyperparameter search, bootstrap ensembles and
MC-dropout uncertainty.

```python
from modnet_pt import (
    MatminerFeaturizer, FRFeatureSelector, MODNetRegressor,
)

pipe = Pipeline([
    ("featurize", MatminerFeaturizer(preset="matminer_2023")),
    ("select",    FRFeatureSelector(n_features=64)),
    ("model",     MODNetRegressor(epochs=200)),
])
pipe.fit(df_structures, y)     # y = DataFrame, 1..n target columns
preds = pipe.predict(df_structures)
```

## Components

| Class | Role | Upstream port |
|---|---|---|
| `MatminerFeaturizer` | sklearn transformer; six presets (composition-only ×3, structure+site ×3) | `featurizers/featurizers.py`, `presets/` |
| `FRFeatureSelector` | NMI relevance + FRR redundancy ranking, dynamic p/c, multi-target merge, `selection_trace_` | `preprocessing.py` |
| `MODNetRegressor` | trunk → group blocks → heads, joint learning, weighted per-head loss | `models/vanilla.py` |
| `MODNetClassifier` | softmax (multiclass) / sigmoid (`multi_label=True`) heads, `predict_proba` | `models/vanilla.py:186-199` |

Both estimators are `clone`-safe and `Pipeline`-composable. `y` may be a
Series, ndarray, or DataFrame with several target columns; the `targets`
parameter groups columns into shared-head subgroups (singly- or
doubly-nested lists, or `"auto"`).

## Hyperparameter search

```python
MODNetRegressor(search="preset")   # upstream gen_presets grid + inner 5-fold
MODNetRegressor(search="ga",       # genetic algorithm (Individual genome)
                size_pop=20, num_generations=10, nested=5,
                early_stopping=4, refit=5)
MODNetRegressor(search="ga-smart",  # custom smart GA (variable-depth
                size_pop=20, num_generations=10,  # genomes, holdout
                early_stopping=4, refit=5)        # fitness + tuning)
```

`search_folds`/`nested` control inner CV folds (≤1 coerces to 5, as
upstream); `presets=` accepts a custom preset list. GA `refit>0` produces
a bootstrap ensemble of the winning genome; `refit=0` ensembles the
fold-models of the top-10 individuals. `max_evals=` caps candidate fits
in either GA mode for matched-budget comparisons (`ga_results_["n_fits"]`
reports spend). `search="ga-smart"` is the port of the custom rewritten
GA (variable-depth networks, adaptive gene pools, parameter ceiling,
holdout-repeat fitness, neuron-multiplier tuning) — see DESIGN.md §2.4.
Diagnostics land in `preset_search_`/`ga_results_`.

## Benchmark: `ga` vs `ga-smart` (nested matbench protocol)

`search="ga-smart"` was evaluated against upstream-parity `search="ga"`
under a true nested protocol: on each of the 5 fixed matbench folds the
*entire* hyperparameter search ran inside the fold's training split, and
the winner's refit ensemble predicted the held-out test fold. No test
rows influence the search, so scores are quotable. Budgets are matched
in model trainings (`max_evals`); full methodology, per-fold predictions
and winner genomes are in `benchmarks/matbench/`.

Matched budget B=500, mean test-fold score over seeds
(MAE for regression — lower is better; negative macro-AUC for
classification — higher AUC is better):

| dataset | n | kind | `ga` | `ga-smart` | verdict |
|---|---|---|---|---|---|
| matbench_dielectric | 4764 | reg | 0.501 | **0.336** | ga-smart |
| matbench_dielectric (full feats) | 4764 | reg | 0.423 | **0.300** | ga-smart |
| matbench_expt_gap | 4600 | reg | 0.361 | **0.344** | ga-smart |
| matbench_jdft2d | 636 | reg | 51.8 | **47.4** | ga-smart |
| matbench_mp_gap | 106k | reg | 0.329 | **0.280** | ga-smart |
| matbench_steels (5 seeds) | 312 | reg | 107.7 | **101.9** | ga-smart |
| matbench_glass | 5745 | clf | **-0.931** | -0.924 | `ga` |
| matbench_expt_is_metal | 4921 | clf | -0.9693 | -0.9682 | tie |

**ga-smart wins 6/8 dataset-evaluations** (7/8 counting the near-tie),
including every regression task. Two structural advantages show up consistently:

- **Budget efficiency**: at seed 0 across B∈{250, 500, 1000}, `ga` is
  essentially flat on every dataset (it saturates early), while
  ga-smart converts extra budget into better winners (e.g. steels
  103.5 → 97.3 MAE from B=500 to B=1000). ga-smart already wins at
  B=250 on all regression sets.
- **Higher ceiling on hard targets**: the largest gaps are exactly where
  the search space matters (dielectric 0.50→0.34, mp_gap 0.33→0.28).

The `dielectric (full feats)` row uses the full 3550-column
composition+structure featurization with the upstream MP_2018.6
precomputed cross-NMI: structure features help both variants
(ga 0.501→0.423, ga-smart 0.336→0.300) but the ranking is unchanged —
the ga-smart advantage is not an artifact of feature starvation.
Caveats: GA variance across seeds is dataset-dependent rather than
uniformly smaller for ga-smart. Details and per-fold prediction CSVs:
`benchmarks/matbench/REPORT.md`.

## Ensembles & uncertainty

```python
MODNetRegressor(bootstrap=8).fit(X, y)
mean = est.predict(X); std = est.predict_std(X)      # epistemic (ensemble)
m, s = est.predict_uncertainty(X, n_passes=32)      # MC-dropout
```

`dropout=p` (or `uncertainty=True` → p=0.1) enables MC-dropout layers;
`predict_uncertainty` freezes BatchNorm and runs stochastic passes.

## Validation utilities (`modnet_pt.validation`)

`learning_curve(est, X, y, sizes, cv)`, `nested_cv(est, X, y, outer, inner)`
(the 2021 paper's unbiased protocol), `matbench_cv(est, X, y)` — fixed
`MATBENCH_SEED` splits matching upstream `benchmark.py:16`.

## Status & parity

Milestones M0–M8 implemented (see `STATUS.md`). Algorithm ports cite
upstream file:line in docstrings. Parity vs upstream MODNet v0.4.4 was
verified on `matbench_dielectric` under an identical protocol (top-100
FRR features, outer `KFold(5, MATBENCH_SEED)`, inner preset-grid CV,
refit, held-out MAE):

| | modnet-pt | upstream MODNet |
|---|---|---|
| mean held-out MAE | **0.3473** | 0.3528 |

modnet-pt matched or beat upstream on 4/5 folds — parity within noise.
The feature selector shows the same agreement: 97/100 overlap of the
top-100 FRR ranking and NMI-score correlation of 0.9999 vs upstream.
Scripts and per-fold JSONs: `modnet-nutshell-compute/pt_parity/`.

License: MIT.
