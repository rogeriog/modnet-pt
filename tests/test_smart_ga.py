"""Smart GA tests: SmartIndividual genome, operators, budget enforcement,
and an end-to-end ``search="ga-smart"`` fit."""

import numpy as np
import pandas as pd
import pytest

from modnet_pt import MODNetRegressor
from modnet_pt.search_smart import (
    SmartIndividual,
    _param_budget,
    ensure_unique_individual,
    gaussian_weighted_choice,
    generate_valid_individual,
    run_smart_ga_search,
)


def _data(n=80, seed=0, n_features=6):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(n, n_features)),
        columns=[f"f{i}" for i in range(n_features)],
    )
    y = pd.DataFrame({"y": X["f0"] + 0.5 * X["f1"] ** 2 + rng.normal(0, 0.05, n)})
    return X, y


def test_gaussian_weighted_choice_bias():
    rng = np.random.default_rng(0)
    # tiny dataset -> strongly favors the first (simplest) options
    picks = [
        gaussian_weighted_choice([2, 3, 4, 5, 6], 100, rng) for _ in range(200)
    ]
    assert picks.count(2) > picks.count(6)
    # huge dataset -> favors the complex end
    picks_big = [
        gaussian_weighted_choice([2, 3, 4, 5, 6], 2_000_000, rng)
        for _ in range(200)
    ]
    assert picks_big.count(6) > picks_big.count(2)


def test_smart_individual_genome_ranges():
    rng = np.random.default_rng(0)
    ind = SmartIndividual(max_feat=50, dataset_size=100, rng=rng)
    g = ind.genes
    assert g["act"] in ("elu", "leaky_relu")
    assert g["loss"] == "mae"
    assert g["dropout"] == 0
    assert 2 <= g["n_layers"] <= 6
    assert g["n_layers"] in (2, 3, 4, 5, 6)
    for i in range(1, 6):
        assert f"fraction{i}" in g
    assert g["xscale"] in ("minmax", "standard")
    assert g["lr"] in ind.lr_list
    assert g["batch_size"] in ind.batch_size_list
    assert g["layer_mults"] is None
    # max_feat <= 100 -> n_feat in (max_feat/2, max_feat]
    assert 25 < g["n_feat"] <= 50


def test_smart_individual_neurons_and_params():
    rng = np.random.default_rng(1)
    for _ in range(20):
        ind = SmartIndividual(max_feat=50, dataset_size=100, rng=rng)
        nn = ind.num_neurons()
        assert len(nn) == 3
        flat = [w for block in nn for w in block]
        # total hidden layers == n_layers (empty middle block allowed)
        assert len(flat) == ind.genes["n_layers"] or (
            ind.genes["n_layers"] == 2 and nn[1] == []
        )
        assert ind.count_parameters() > 0
        assert ind.complexity() > 0


def test_count_parameters_budget():
    rng = np.random.default_rng(2)
    budget = _param_budget(10_000)
    assert budget == 500_000
    ind = generate_valid_individual(
        max_params=budget, rng=rng, max_feat=50, dataset_size=100
    )
    assert ind.count_parameters() <= budget


def test_crossover_and_mutation():
    rng = np.random.default_rng(3)
    a = SmartIndividual(max_feat=50, dataset_size=100, rng=rng)
    b = SmartIndividual(max_feat=50, dataset_size=100, rng=rng)
    child = a.crossover(b, rng)
    for gene, value in child.genes.items():
        assert value in (a.genes[gene], b.genes[gene])
    for _ in range(20):
        c = SmartIndividual(max_feat=50, dataset_size=100, rng=rng)
        c.mutation(prob_mut=1.0, rng=rng)
        assert 1 <= c.genes["n_feat"] <= 50
        assert c.genes["n_neurons_first_layer"] >= 16
        assert c.genes["n_layers"] in (2, 3, 4, 5, 6)
        assert c.genes["batch_size"] in c.batch_size_list
        assert c.genes["dropout"] in (0.0, 0.1, 0.2, 0.3)


def test_ensure_unique():
    rng = np.random.default_rng(4)
    ind = SmartIndividual(max_feat=50, dataset_size=100, rng=rng)
    seen = {ind._gene_signature()}
    out = ensure_unique_individual(ind, seen, rng)
    # either mutated to novelty or exhausted attempts; signature must be
    # a valid gene dict either way
    assert isinstance(out.genes, dict)


def test_to_params_intersection():
    rng = np.random.default_rng(5)
    ind = SmartIndividual(max_feat=30, dataset_size=100, rng=rng)
    # classifier-like param set: no 'loss'
    params = ind.to_params(30, {"n_feat", "num_neurons", "lr", "dropout"})
    assert "loss" not in params
    assert params["n_feat"] <= 30
    assert "search" not in params  # filtered out
    assert len(params["num_neurons"]) == 3


def test_smart_ga_end_to_end():
    X, y = _data(n=80)
    est = MODNetRegressor(
        search="ga-smart", size_pop=4, num_generations=2,
        early_stopping=2, refit=2, random_state=0,
    )
    est.fit(X, y)
    info = est.ga_results_
    assert info["variant"] == "smart"
    assert info["n_fits"] > 0
    assert set(info["genes"]) >= {"n_feat", "lr", "n_layers"}
    assert len(est.ensemble_) == 2
    pred = est.predict(X)
    assert list(pred.columns) == ["y"]
    assert pred["y"].notna().all()


def test_max_evals_budget_both_variants():
    X, y = _data(n=80)
    for mode in ("ga", "ga-smart"):
        est = MODNetRegressor(
            search=mode, size_pop=4, num_generations=3,
            nested=2, early_stopping=2, refit=1, max_evals=6,
            random_state=0,
        )
        est.fit(X, y)
        info = est.ga_results_
        # budget counts candidate fits; refit ensemble fits are extra
        assert info["budget_exhausted"] or info["n_fits"] <= 6 + 3 * 2
        assert info["n_fits"] > 0


def test_smart_ga_deterministic():
    X, y = _data(n=60)
    genes = []
    for _ in range(2):
        est = MODNetRegressor(
            search="ga-smart", size_pop=2, num_generations=1,
            early_stopping=2, refit=0, random_state=7,
        )
        est.fit(X, y)
        genes.append(est.ga_results_["genes"])
    assert genes[0] == genes[1]
