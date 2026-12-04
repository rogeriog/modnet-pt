"""Smart GA — port of the customized ``FitGenetic`` (``fit_genetic.py``,
2026-03 revision of the modnet_hyper_opt experiments).

This is NOT an upstream-parity port: it is Rogério's own rewritten genetic
algorithm, ported faithfully where the semantics translate to the sklearn
contract. Reference: ``modnet_hyper_opt.tar.gz`` → ``hyper_opt/
fit_genetic.py`` (functions cited by name below).

Algorithmic features ported:
  - ``gaussian_weighted_choice``: dataset-size-biased gene pools (small
    data -> simpler nets).
  - Dynamic batch-size pool (<=500 steps/epoch, powers of two, cap
    131072) and LR tiers keyed to the base batch size.
  - Variable depth: ``n_layers`` in 2..6 with ``fraction1..5`` and
    ``layer_mults``; new ``dropout`` gene.
  - Parameter ceiling: ``count_parameters`` rejects architectures above
    ``max(500_000, 0.7 * dataset_size)`` at init, crossover and mutation.
  - Uniqueness enforcement via gene signatures.
  - Progressive-fidelity fitness: repeated 80/20 holdouts, 3 repeats for
    generations < 10 then 5; parents re-scored when fidelity increases.
  - Elitist anchoring: every child is ``best.crossover(candidate)``;
    candidates are archive members with loss <= median (excluding best),
    weighted by ``complexity**-0.5 + 1/loss**5``.
  - Scheduled mutation rate 0.2 -> 0.3 -> 0.5 across generations.
  - Post-GA ``grid_search_neuron_tuning``: randomized per-layer width
    multipliers {0.8, 1.0, 1.2}^n_layers (<=10 configs incl. baseline),
    3-fold CV on the search subset.

Documented deviations from the reference implementation:
  - Seeded ``np.random.Generator`` everywhere (reference uses unseeded
    ``random``/``np.random`` globals).
  - Serial evaluation (reference uses a multiprocessing pool with GPU
    worker mapping); ``max_evals`` budget support added for matched-budget
    benchmarks — the reference has no such knob.
  - Candidate early stopping monitors an *internal* 20% holdout of the
    train fold (``val_fraction=0.2``) instead of the fitness holdout —
    avoids selecting on the same data used for fitness.
  - ``num_neurons`` mapping: the flat layer-width list is split into the
    3 block structure of ``TrunkMultiHead`` (trunk/group/head) as evenly
    as possible, since the reference's patched vanilla model accepted a
    different layout.
  - ``layer_mults`` are stored on the winning genome for the tuning
    stage; ``count_parameters``/``complexity`` treat a missing
    ``layer_mults`` as all-ones, matching the reference.
  - Proxy subsetting (>``sample_threshold`` rows) is kept, but the
    reference's stratification fallback and seed handling are reproduced
    with the seeded RNG.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from modnet_pt.ensembles import fit_bootstrap_members
from modnet_pt.search import kfold_splits

_PARAM_BUDGET_FLOOR = 500_000
_PARAM_BUDGET_DATA_FRACTION = 0.7
_MAX_STEPS_PER_EPOCH = 500
_MAX_BATCH_SIZE = 131072
_FRACTION_LIST = [1, 1, 0.75, 0.5, 0.25]
_ACTIVATION_LIST = ["elu", "leaky_relu"]
_XSCALE_LIST = ["minmax", "standard"]
_DROPOUT_LIST = [0.0, 0.1, 0.2, 0.3]
_N_LAYERS_OPTIONS = [2, 3, 4, 5, 6]
_NFL_OPTIONS = [32, 64, 128, 256, 512, 1024, 2048]
_GA_EPOCHS = 800
_SEARCH_VAL_FRACTION = 0.2
_TUNING_MULTIPLIERS = [0.8, 1.0, 1.2]
_TUNING_MAX_CONFIGS = 10
_TUNING_FOLDS = 3
_SAMPLE_THRESHOLD = 5000


def gaussian_weighted_choice(options: list, dataset_size: int, rng,
                             slope: float = 1.0, min_prob: float = 0.05):
    """Gaussian-probability choice over discrete options, biased toward the
    simple end for small datasets (``dataset_size / 2e6`` normalizes the
    target index). Port of ``gaussian_weighted_choice``."""
    options = list(options)
    normalized = min(dataset_size / 2_000_000, 1.0)
    desired_index = normalized * (len(options) - 1)
    sigma = max(0.3, (len(options) - 1) / (2 * slope))
    weights = [
        math.exp(-((i - desired_index) ** 2) / (2 * sigma**2))
        for i in range(len(options))
    ]
    total = sum(weights)
    probs = [w / total for w in weights] if total else [1 / len(weights)] * len(weights)
    probs = [max(p, min_prob) for p in probs]
    probs = [p / sum(probs) for p in probs]
    return options[int(rng.choice(len(options), p=probs))]


class SmartIndividual:
    """Genome of the smart GA: variable-depth MLP + training hyperparams.

    Port of the reference ``Individual`` (fit_genetic.py:170-543)."""

    def __init__(self, max_feat: int, dataset_size: int,
                 rng: np.random.Generator):
        self.max_feat = max_feat
        self.dataset_size = dataset_size
        self.rng = rng

        # Dynamic batch pool: <= ~500 steps/epoch, powers of two, hard cap.
        ideal_min_batch = max(
            16, int(dataset_size / _MAX_STEPS_PER_EPOCH)
        )
        base_batch = int(2 ** math.ceil(math.log2(ideal_min_batch)))
        self.batch_size_list = sorted(
            {min(base_batch * (2**i), _MAX_BATCH_SIZE) for i in range(5)}
        )

        # LR tiers keyed to the base batch size.
        if base_batch >= 4096:
            self.lr_list = [0.005, 0.01, 0.05, 0.1, 0.5]
        elif base_batch >= 512:
            self.lr_list = [0.001, 0.005, 0.01, 0.05, 0.1]
        else:
            self.lr_list = [0.0005, 0.001, 0.005, 0.01, 0.05]

        self.genes = {
            "act": _ACTIVATION_LIST[int(rng.integers(len(_ACTIVATION_LIST)))],
            "loss": "mae",
            "dropout": 0,
            "n_neurons_first_layer": gaussian_weighted_choice(
                _NFL_OPTIONS, dataset_size, rng
            ),
            "fraction1": _FRACTION_LIST[int(rng.integers(len(_FRACTION_LIST)))],
            "fraction2": _FRACTION_LIST[int(rng.integers(len(_FRACTION_LIST)))],
            "fraction3": _FRACTION_LIST[int(rng.integers(len(_FRACTION_LIST)))],
            "fraction4": _FRACTION_LIST[int(rng.integers(len(_FRACTION_LIST)))],
            "fraction5": _FRACTION_LIST[int(rng.integers(len(_FRACTION_LIST)))],
            "xscale": _XSCALE_LIST[int(rng.integers(len(_XSCALE_LIST)))],
            "lr": gaussian_weighted_choice(self.lr_list, dataset_size, rng),
            "batch_size": gaussian_weighted_choice(
                self.batch_size_list, dataset_size, rng
            ),
            "epochs": _GA_EPOCHS,
            "n_feat": self._sample_n_feat(max_feat, rng),
            "n_layers": gaussian_weighted_choice(
                _N_LAYERS_OPTIONS, dataset_size, rng
            ),
            "layer_mults": None,
        }

    @staticmethod
    def _sample_n_feat(max_feat: int, rng) -> int:
        """n_feat gene ranges (same scheme as upstream ``Individual``)."""
        max_feat = max(2, int(max_feat))
        if max_feat <= 100:
            b = int(max_feat / 2)
            return int(rng.integers(1, b + 1)) + b
        if max_feat < 2000:
            return 10 * int(rng.integers(1, int(max_feat / 10) + 1))
        m = int(np.sqrt(max_feat))
        return int(rng.integers(1, m + 1)) ** 2

    def _gene_signature(self) -> str:
        return str(tuple(sorted(self.genes.items())))

    def _flat_neurons(self):
        """Layer widths as a flat list (``_compute_neurons``,
        fit_genetic.py:404-426), clamped to >= 1."""
        n_layers = self.genes["n_layers"]
        mults = self.genes.get("layer_mults") or [1.0] * n_layers
        widths = [int(self.genes["n_neurons_first_layer"] * mults[0])]
        for i in range(1, n_layers):
            width = int(self.genes["n_neurons_first_layer"])
            for j in range(1, i + 1):
                width *= self.genes[f"fraction{j}"]
            width = int(width * mults[i])
            widths.append(width)
        return [max(1, w) for w in widths]

    def num_neurons(self):
        """Map the flat width list onto the 3-block ``num_neurons``
        contract of ``TrunkMultiHead`` (trunk/group/head), splitting the
        layers as evenly as possible (documented deviation)."""
        widths = self._flat_neurons()
        k = len(widths)
        bounds = np.rint(np.linspace(0, k, 4)).astype(int)
        blocks = [
            [int(w) for w in widths[bounds[i] : bounds[i + 1]]]
            for i in range(3)
        ]
        return blocks  # an empty middle block is a valid identity layer

    def count_parameters(self) -> int:
        """Trainable-parameter estimate (``count_parameters``,
        fit_genetic.py:283-300; single-output approximation as upstream)."""
        prev = int(self.genes["n_feat"])
        total = 0
        for width in self._flat_neurons():
            total += prev * width + width
            prev = width
        return total + prev + 1

    def complexity(self) -> float:
        """log-product of layer widths (``complexity``, fit_genetic.py:428-439)."""
        return float(sum(math.log(w) for w in self._flat_neurons()))

    def crossover(self, partner: "SmartIndividual",
                  rng: np.random.Generator) -> "SmartIndividual":
        """Uniform crossover over the gene dict (fit_genetic.py:301-327)."""
        keys = list(self.genes)
        mother = set(
            rng.choice(len(keys), size=len(keys) // 2, replace=False).tolist()
        )
        child_genes = {
            k: self.genes[k] if i in mother else partner.genes[k]
            for i, k in enumerate(keys)
        }
        child = SmartIndividual(self.max_feat, self.dataset_size, rng)
        child.genes = child_genes
        return child

    def mutation(self, prob_mut: float, rng: np.random.Generator) -> None:
        """Per-gene probabilistic mutation (fit_genetic.py:329-402).
        Each sub-mutation fires with its own inner probability on top of
        ``prob_mut``, exactly as upstream."""
        if rng.random() >= prob_mut:
            return

        # n_feat: ±10% of itself, clamped to [1, max_feat]
        if rng.random() < 0.5:
            span = int(0.1 * self.genes["n_feat"])
            if span:
                nf = int(
                    abs(
                        self.genes["n_feat"]
                        + int(rng.integers(-span, span + 1))
                    )
                )
                self.genes["n_feat"] = min(max(1, nf), self.max_feat)

        # first-layer width: ×{0.8,0.9,1.1,1.2}, floor 16
        if rng.random() < 0.5:
            factor = (0.8, 0.9, 1.1, 1.2)[int(rng.integers(4))]
            self.genes["n_neurons_first_layer"] = max(
                16, int(self.genes["n_neurons_first_layer"] * factor)
            )

        # one existing fraction ±0.25, floored at 0
        if rng.random() < 0.5:
            n_layers = self.genes["n_layers"]
            frac_keys = (
                [f"fraction{i}" for i in range(1, n_layers)]
                if n_layers > 1
                else []
            )
            if frac_keys:
                key = frac_keys[int(rng.integers(len(frac_keys)))]
                delta = 0.25 if rng.random() < 0.5 else -0.25
                self.genes[key] = max(0.0, self.genes[key] + delta)

        # n_layers: nudged within [2, 5]; 6 is absorbing (upstream quirk)
        if rng.random() < 0.3:
            cur = self.genes["n_layers"]
            if 2 < cur < 5:
                self.genes["n_layers"] = cur + (1 if rng.random() < 0.5 else -1)
            elif cur == 5:
                self.genes["n_layers"] = cur - 1
            elif cur == 2:
                self.genes["n_layers"] = cur + 1

        # batch size ×{1/2,1,2}; resample if it leaves the gene pool
        if rng.random() < 0.3:
            self.genes["batch_size"] = int(
                self.genes["batch_size"] * 2 ** int(rng.integers(-1, 2))
            )
            if self.genes["batch_size"] not in self.batch_size_list:
                self.genes["batch_size"] = self.batch_size_list[
                    int(rng.integers(len(self.batch_size_list)))
                ]

        # categorical genes
        if rng.random() < 0.3:
            self.genes["act"] = _ACTIVATION_LIST[
                int(rng.integers(len(_ACTIVATION_LIST)))
            ]
        if rng.random() < 0.2:
            self.genes["lr"] = self.lr_list[int(rng.integers(len(self.lr_list)))]
        if rng.random() < 0.2:
            self.genes["dropout"] = _DROPOUT_LIST[
                int(rng.integers(len(_DROPOUT_LIST)))
            ]

    def to_params(self, n_feat_avail: int, estimator_params) -> dict:
        """Genome -> estimator params, intersected with ``get_params``
        (classifiers have no ``loss``). Early stopping monitors an internal
        holdout (``val_fraction``) with the reference's patience=30,
        min_delta=1e-3, 800 epochs."""
        raw = {
            "n_feat": min(int(self.genes["n_feat"]), n_feat_avail),
            "num_neurons": self.num_neurons(),
            "act": self.genes["act"],
            "lr": self.genes["lr"],
            "batch_size": self.genes["batch_size"],
            "epochs": _GA_EPOCHS,
            "xscale": self.genes["xscale"],
            "loss": self.genes["loss"],
            "dropout": self.genes["dropout"],
            "search": "none",
            "patience": 30,
            "min_delta": 0.001,
            "val_fraction": _SEARCH_VAL_FRACTION,
        }
        return {k: v for k, v in raw.items() if k in estimator_params}


def generate_valid_individual(max_params: int, rng,
                              **kwargs) -> SmartIndividual:
    """Sample until the parameter budget is satisfied (<=50 attempts,
    fallback nfl=64/n_layers=2 — fit_genetic.py:145-157)."""
    for _ in range(50):
        ind = SmartIndividual(rng=rng, **kwargs)
        if ind.count_parameters() <= max_params:
            return ind
    ind = SmartIndividual(rng=rng, **kwargs)
    ind.genes["n_neurons_first_layer"] = 64
    ind.genes["n_layers"] = 2
    return ind


def ensure_unique_individual(individual: SmartIndividual,
                             evaluated_signatures: set,
                             rng) -> SmartIndividual:
    """Mutate until the gene signature is novel (<=5 attempts —
    fit_genetic.py:159-167)."""
    attempts = 0
    while (
        individual._gene_signature() in evaluated_signatures
        and attempts < 5
    ):
        individual.mutation(1.0, rng)
        attempts += 1
    return individual


def _param_budget(dataset_size: int) -> int:
    return max(
        _PARAM_BUDGET_FLOOR,
        int(_PARAM_BUDGET_DATA_FRACTION * dataset_size),
    )


def _holdout_splits(n: int, repeats: int, val_fraction: float,
                    y_first, classification: bool, multi_label: bool,
                    rng):
    """Repeated stratified 80/20 holdouts (``_generate_splits``,
    fit_genetic.py:709-736). Stratification only for single-label
    classification; unstratified fallback on rare-class failures."""
    idx = np.arange(n)
    stratify = (
        y_first
        if (classification and not multi_label and y_first is not None)
        else None
    )
    splits = []
    for _ in range(repeats):
        seed = int(rng.integers(0, 2**31))
        try:
            tr, va = train_test_split(
                idx, test_size=val_fraction, stratify=stratify,
                shuffle=True, random_state=seed,
            )
        except ValueError:
            tr, va = train_test_split(
                idx, test_size=val_fraction, shuffle=True,
                random_state=seed,
            )
        splits.append((tr, va))
    return splits


def _eval_population(estimator, individuals, X, y, splits, n_feat_avail,
                     keep_models: bool, budget):
    """Mean holdout score per individual. ``budget`` is a single-element
    list acting as a mutable eval counter: an individual is evaluated
    all-or-nothing (needs ``len(splits)`` fits) so partial-fold scores
    never compete with full ones."""
    n = len(individuals)
    scores = np.full(n, np.inf)
    models = [None] * n if keep_models else None
    keys = set(estimator.get_params())
    base_seed = getattr(estimator, "random_state", None)
    n_evals = 0
    for i, ind in enumerate(individuals):
        if budget is not None and budget[0] < len(splits):
            break
        fold_scores = []
        fold_models = []
        for j, (tr_idx, va_idx) in enumerate(splits):
            cand = clone(estimator)
            cand.set_params(**ind.to_params(n_feat_avail, keys))
            if base_seed is not None:
                cand.set_params(
                    random_state=base_seed * 100003 + i * 131 + j
                )
            cand.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            try:
                ind.genes["epochs"] = int(len(cand.history_["loss"]))
            except (AttributeError, KeyError, TypeError):
                pass
            fold_scores.append(
                cand._preset_val_score(
                    X.iloc[va_idx], y.iloc[va_idx], loss=ind.genes["loss"]
                )
            )
            if keep_models:
                fold_models.append(cand)
            n_evals += 1
            if budget is not None:
                budget[0] -= 1
        scores[i] = float(np.mean(fold_scores))
        if keep_models:
            models[i] = fold_models
    return scores, models, n_evals


def _tune_neurons(estimator, best_individual, X, y, rng,
                  classification: bool, multi_label: bool, budget,
                  n_feat_avail: int):
    """Randomized per-layer multiplier search (``grid_search_neuron_tuning``,
    fit_genetic.py:803-937): {0.8,1.0,1.2}^n_layers capped at 10 configs
    including the all-ones baseline, scored by 3-fold CV mean loss."""
    n_layers = best_individual.genes["n_layers"]
    n = len(X)
    default_mults = [1.0] * n_layers
    if n < _TUNING_FOLDS or n < 20:
        return default_mults, float("inf")

    y_first = y.iloc[:, 0].values if classification else None
    cv_splits = kfold_splits(
        n, y_first=y_first, n_splits=_TUNING_FOLDS,
        classification=classification,
    )

    all_candidates = list(
        itertools.product(_TUNING_MULTIPLIERS, repeat=n_layers)
    )
    baseline = tuple(default_mults)
    if len(all_candidates) > _TUNING_MAX_CONFIGS:
        pool = [c for c in all_candidates if c != baseline]
        idx = rng.choice(len(pool), size=_TUNING_MAX_CONFIGS - 1,
                         replace=False)
        configs = [list(baseline)] + [list(pool[i]) for i in idx]
    else:
        configs = [list(c) for c in all_candidates]
        if list(baseline) not in configs:
            configs.insert(0, list(baseline))

    best_mults = list(default_mults)
    best_loss = float("inf")
    for config in configs:
        if budget is not None and budget[0] < len(cv_splits):
            break
        temp = SmartIndividual(
            best_individual.max_feat, best_individual.dataset_size, rng
        )
        temp.genes = dict(best_individual.genes)
        temp.genes["layer_mults"] = list(config)
        scores, _, _ = _eval_population(
            estimator, [temp], X, y, cv_splits, n_feat_avail,
            keep_models=False, budget=budget,
        )
        loss = float(scores[0]) if np.isfinite(scores[0]) else float("inf")
        if loss < best_loss:
            best_loss = loss
            best_mults = list(config)
    return best_mults, best_loss


def _proxy_subset(X, y, classification: bool, multi_label: bool,
                  sample_threshold: int, rng):
    """Equilibrated proxy subset for large datasets (``FitGenetic.__init__``,
    fit_genetic.py:566-610): stratified on the first target for
    single-label classification with random fallback."""
    n = len(X)
    if n <= sample_threshold:
        return np.arange(n)
    if classification and not multi_label:
        stratify = y.iloc[:, 0].values
        try:
            _, subset = train_test_split(
                np.arange(n), test_size=sample_threshold,
                stratify=stratify,
                random_state=int(rng.integers(0, 2**31)),
            )
            return np.sort(subset)
        except ValueError:
            pass
    return np.sort(
        rng.choice(n, size=sample_threshold, replace=False)
    )


def run_smart_ga_search(estimator, X: pd.DataFrame, y: pd.DataFrame, *,
                        classification: bool, size_pop: int = 20,
                        num_generations: int = 10, prob_mut=None,
                        early_stopping: int = 4, refit: int = 5,
                        loss: str = "mae", seed=None, max_evals=None,
                        nested: int = 5,  # accepted for call symmetry; unused
                        sample_threshold: int = _SAMPLE_THRESHOLD,
                        val_fraction: float = _SEARCH_VAL_FRACTION):
    """Smart GA search — port of ``FitGenetic.run`` (fit_genetic.py:939-1178).

    Returns ``(members, best_params, info)`` like :func:`run_ga_search`,
    where ``members`` is the refit ensemble. ``max_evals`` caps the number
    of candidate fits (fitness + neuron-tuning evaluations); unevaluated
    individuals score ``inf`` and are reported via ``info``.
    """
    rng = np.random.default_rng(
        seed if seed is not None else (estimator.random_state or 0)
    )
    multi_label = bool(getattr(estimator, "multi_label", False))
    n_full = len(X)
    n_feat_avail = X.shape[1]
    dataset_size = n_full  # target_dataset_size (param budget + gene pools)

    subset = _proxy_subset(X, y, classification, multi_label,
                           sample_threshold, rng)
    Xs, ys = X.iloc[subset], y.iloc[subset]
    n_sub = len(Xs)

    max_params = _param_budget(dataset_size)
    keep_models = refit == 0  # only refit==0 needs stored fold models
    budget = [max_evals] if max_evals is not None else None
    total_evals = 0

    def _repeats(gen: int) -> int:
        return 3 if gen < 10 else 5

    final_repeats = _repeats(num_generations - 1)
    y_first = ys.iloc[:, 0].values if classification else None

    # --- Generation 0: 3x oversampled initial pool ---
    pop = [
        generate_valid_individual(
            max_params, rng,
            max_feat=(
                (2 * n_feat_avail) // 3 if i % 3 == 0 else n_feat_avail
            ),
            dataset_size=dataset_size,
        )
        for i in range(size_pop * 3)
    ]
    splits = _holdout_splits(
        n_sub, _repeats(0), val_fraction, y_first, classification,
        multi_label, rng,
    )
    current_repeats = _repeats(0)
    scores, models, ev = _eval_population(
        estimator, pop, Xs, ys, splits, n_feat_avail, keep_models, budget
    )
    total_evals += ev
    order = np.argsort(scores)
    val_loss = scores
    individuals = list(pop)
    model_sets = list(models) if keep_models else None

    best_individual = individuals[order[0]]
    all_historical = [float(val_loss[order[0]])]
    evaluated = {ind._gene_signature() for ind in individuals}
    generations_run = 1

    # --- Main loop ---
    for gen in range(1, num_generations):
        reps = _repeats(gen)
        if reps != current_repeats:
            # fidelity bump: new splits, parents re-scored (fit_genetic.py:1033-1046)
            splits = _holdout_splits(
                n_sub, reps, val_fraction, y_first, classification,
                multi_label, rng,
            )
            current_repeats = reps
            scores, models, ev = _eval_population(
                estimator,
                [individuals[i] for i in order[:size_pop]],
                Xs, ys, splits, n_feat_avail, keep_models, budget,
            )
            total_evals += ev
            val_loss = scores
            individuals = [individuals[i] for i in order[:size_pop]]
            if keep_models:
                model_sets = list(models)
            order = np.argsort(val_loss)
            best_individual = individuals[order[0]]

        fixed = best_individual
        losses = np.asarray(val_loss, dtype=float)
        finite = np.isfinite(losses)
        median_loss = (
            float(np.median(losses[finite])) if finite.any() else np.inf
        )

        best_idx = int(order[0])
        candidate_idx = [
            i for i in range(len(losses))
            if i != best_idx and finite[i] and losses[i] <= median_loss
        ]
        if not candidate_idx:
            candidate_idx = [
                i for i in range(len(losses))
                if i != best_idx and finite[i]
            ]
        candidates = [individuals[i] for i in candidate_idx]
        if not candidates:
            break

        # parent weights = complexity^-0.5 + 1/loss^5 (fit_genetic.py:1066-1085)
        comp_logs = np.array([c.complexity() for c in candidates])
        comp_scores = (comp_logs + 1e-8) ** (-0.5)
        if comp_scores.sum() == 0:
            comp_scores = np.ones_like(comp_scores)
        comp_scores /= comp_scores.sum()

        loss_vals = np.array([losses[i] for i in candidate_idx])
        if np.all(loss_vals > 0):
            denom = loss_vals
        else:
            # classification fitness is -AUC (negative); shift to a
            # positive badness so 1/x^5 stays meaningful (documented).
            denom = loss_vals - loss_vals.min() + 1e-8
        loss_scores = 1.0 / denom**5
        loss_scores = np.where(np.isfinite(loss_scores), loss_scores, 0.0)
        if loss_scores.sum() == 0:
            loss_scores = np.ones_like(loss_scores)
        loss_scores /= loss_scores.sum()

        weights = comp_scores + loss_scores
        weights = (
            weights / weights.sum()
            if weights.sum() > 0
            else np.full(len(candidates), 1.0 / len(candidates))
        )

        fathers = [
            candidates[int(i)]
            for i in rng.choice(
                len(candidates), size=size_pop, replace=True, p=weights
            )
        ]

        children = []
        pm = (
            prob_mut
            if prob_mut is not None
            else (
                0.2
                if gen < num_generations // 3
                else (0.5 if gen >= 2 * (num_generations // 3) else 0.3)
            )
        )
        for dad in fathers:
            child = None
            for _ in range(10):
                child = fixed.crossover(dad, rng)
                child.mutation(pm, rng)
                if child.count_parameters() <= max_params:
                    break
            child = ensure_unique_individual(child, evaluated, rng)
            evaluated.add(child._gene_signature())
            children.append(child)

        child_scores, child_models, ev = _eval_population(
            estimator, children, Xs, ys, splits, n_feat_avail,
            keep_models, budget,
        )
        total_evals += ev

        all_scores = np.concatenate([losses, child_scores])
        all_inds = list(individuals) + children
        all_models = (
            list(model_sets) + list(child_models) if keep_models else None
        )
        order = np.argsort(all_scores)
        val_loss = all_scores
        individuals = all_inds
        if keep_models:
            model_sets = all_models

        best_individual = individuals[order[0]]
        generations_run = gen + 1
        current_best = float(val_loss[order[0]])
        all_historical.append(current_best)

        # early stop only in the final high-fidelity phase
        # (fit_genetic.py:1140-1153)
        if (
            early_stopping is not None
            and current_repeats == final_repeats
            and gen >= early_stopping
            and len(all_historical) > early_stopping + 1
        ):
            past_best = all_historical[-1 - early_stopping]
            if (past_best - current_best) < 0.001:
                break

    # --- Post-GA neuron multiplier tuning on the winner ---
    best_mults, tuning_loss = _tune_neurons(
        estimator, best_individual, Xs, ys, rng, classification,
        multi_label, budget, n_feat_avail,
    )
    best_individual.genes["layer_mults"] = best_mults

    best_params = best_individual.to_params(
        n_feat_avail, set(estimator.get_params())
    )

    if refit:
        template = clone(estimator)
        template.set_params(**best_params)
        members = fit_bootstrap_members(
            template, X, y, n_models=refit,
            seed=int(rng.integers(0, 2**31)),
        )
    else:
        members = []
        if keep_models and model_sets is not None:
            for i in order[:10]:
                if model_sets[i]:
                    members.extend(model_sets[i])

    info = {
        "genes": dict(best_individual.genes),
        "best_params": best_params,
        "scores": np.asarray(val_loss),
        "generations_run": generations_run,
        "n_evaluated": int(np.isfinite(val_loss).sum()),
        "n_fits": total_evals,
        "n_individuals": len(individuals),
        "refit": refit,
        "tuning_loss": tuning_loss,
        "budget_exhausted": bool(
            budget is not None and budget[0] <= 0
        ),
        "variant": "smart",
    }
    return members, best_params, info
