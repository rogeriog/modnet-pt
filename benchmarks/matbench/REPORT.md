# GA hyperparameter search benchmark: `ga` vs `ga-smart` (nested matbench protocol)

## Methodology

- **Protocol**: true nested matbench — for each of the 5 fixed matbench folds (MATBENCH_SEED=18012019), the full hyperparameter search ran *inside the fold* on its 80% training split only; the winner's refit ensemble (refit=5) predicted the held-out test fold. No selection leakage: test rows never influence the search.
- **Features**: matminer composition-only featurization (DeBreuck2020/Matminer2023 presets, ~270 cols). Structure/site features excluded: FRR cross-NMI is O(p^2) and composition-only keeps the input space uniform across datasets. Absolute values are therefore not leaderboard-comparable for structure-bearing datasets.
- **Pipeline per fold**: FRFeatureSelector(n_features=-1) -> MODNet(search=variant, size_pop=20, num_generations=10, early_stopping=4, refit=5, max_evals=B).
- **Budgets/seeds**: B=500 x seeds {0,1,2}; B in {250,1000} x seed 0. `max_evals` counts model trainings (fits), the honest compute currency.
- **Metric**: MAE for regression (lower better), negative macro-AUC for classification (lower = better AUC). Scores are per-test-fold means over 5 folds.
- **Compute**: manneback keira (CPU), fp64, 8 cpus/task.

## Results at B=500 (3 seeds): mean test-fold score across seeds

| dataset | variant | cv mean (seed means) | seed spread (max-min) | per-seed cv means |
|---|---|---|---|---|
| dielectric | ga | 0.5013 | 0.0312 | 0.484, 0.515, 0.504 |
| dielectric | ga-smart | 0.3363 | 0.0052 | 0.334, 0.339, 0.336 |
| dielectric_full | ga | 0.4335 | 0.0245 | 0.446, 0.421 |
| dielectric_full | ga-smart | 0.3004 | 0.0193 | 0.299, 0.311, 0.292 |
| expt_gap | ga | 0.3612 | 0.0085 | 0.356, 0.363, 0.364 |
| expt_gap | ga-smart | 0.3441 | 0.0042 | 0.344, 0.342, 0.346 |
| expt_is_metal | ga | -0.9693 | 0.0020 | -0.968, -0.970, -0.970 |
| expt_is_metal | ga-smart | -0.9682 | 0.0002 | -0.968, -0.968, -0.968 |
| glass | ga | -0.9313 | 0.0013 | -0.932, -0.931, -0.931 |
| glass | ga-smart | -0.9244 | 0.0035 | -0.924, -0.923, -0.926 |
| jdft2d | ga | 51.8364 | 3.9474 | 53.486, 49.539, 52.485 |
| jdft2d | ga-smart | 47.4272 | 2.5015 | 47.166, 46.307, 48.808 |
| mp_gap | ga | 0.3087 | 0.0606 | 0.329, 0.269, 0.328 |
| mp_gap | ga-smart | 0.2802 | 0.0111 | 0.274, 0.282, 0.285 |
| steels | ga | 107.7285 | 10.2859 | 109.450, 107.215, 103.113, 113.399, 105.467 |
| steels | ga-smart | 101.8648 | 12.9450 | 103.495, 105.271, 95.577, 108.522, 96.459 |

## Budget scaling (seed 0)

| dataset | variant | B=250 | B=500 | B=1000 |
|---|---|---|---|---|
| dielectric | ga | 0.5112 | 0.4843 | 0.4928 |
| dielectric | ga-smart | 0.3483 | 0.3339 | 0.3348 |
| dielectric_full | ga | 0.4828 | 0.4458 | 0.4385 |
| dielectric_full | ga-smart | 0.2899 | 0.2986 | 0.2958 |
| expt_gap | ga | 0.3563 | 0.3559 | 0.3547 |
| expt_gap | ga-smart | 0.3422 | 0.3443 | 0.3445 |
| expt_is_metal | ga | -0.9685 | -0.9681 | -0.9689 |
| expt_is_metal | ga-smart | -0.9689 | -0.9682 | -0.9695 |
| glass | ga | -0.9295 | -0.9320 | -0.9303 |
| glass | ga-smart | -0.9228 | -0.9240 | -0.9253 |
| jdft2d | ga | 50.0165 | 53.4859 | 52.4548 |
| jdft2d | ga-smart | 47.4921 | 47.1662 | 46.7252 |
| mp_gap | ga | 0.3261 | 0.3294 | 0.3286 |
| mp_gap | ga-smart | 0.2783 | 0.2739 | 0.2735 |
| steels | ga | 111.3923 | 109.4496 | 107.2029 |
| steels | ga-smart | 103.7410 | 103.4953 | 97.3136 |

## Incomplete combos (1)

- matbench_dielectric_full ga B500 s2: 4/5 folds
