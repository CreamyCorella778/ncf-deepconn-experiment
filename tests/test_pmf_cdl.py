import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "baselines-verification" / "NCF"
DEEPCONN_DIR = ROOT / "baselines-verification" / "DeepCoNN"
for path in (BASELINE_DIR, DEEPCONN_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cdl import CDLModel, make_item_features, train_epoch as train_cdl_epoch
from pmf import (
    DEFAULT_TRIALS as PMF_DEFAULT_TRIALS,
    LATENT_FACTORS,
    REGULARIZATION_VALUES,
    PMFModel,
    build_parameter_grid,
    train_epoch as train_pmf_epoch,
    tune_parameters as tune_pmf_parameters,
)
from compare_models import MODEL_SCRIPTS


def small_ratings():
    return pd.DataFrame(
        {
            "user_idx": [0, 0, 1, 1],
            "item_idx": [0, 1, 1, 2],
            "rating": [5.0, 3.0, 4.0, 2.0],
        }
    )


def test_pmf_trains_and_predicts_explicit_ratings():
    torch.manual_seed(7)
    ratings = small_ratings()
    model = PMFModel(2, 3, factors=4, global_mean=3.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = train_pmf_epoch(
        model,
        optimizer,
        ratings,
        {"batch_size": 2},
        np.random.default_rng(7),
        torch.device("cpu"),
    )

    predictions = model(torch.tensor([0, 1]), torch.tensor([0, 2]))
    assert np.isfinite(loss)
    assert predictions.shape == (2,)
    assert torch.isfinite(predictions).all()


def test_pmf_grid_covers_all_requested_factor_regularization_pairs():
    grid = build_parameter_grid()
    expected = {
        (factors, regularization)
        for factors in (25, 50, 100, 150, 200)
        for regularization in (0.001, 0.01, 0.1, 1.0)
    }

    assert LATENT_FACTORS == (25, 50, 100, 150, 200)
    assert REGULARIZATION_VALUES == (0.001, 0.01, 0.1, 1.0)
    assert PMF_DEFAULT_TRIALS == len(expected) == 20
    assert {
        (params["factors"], params["regularization"]) for params in grid
    } == expected


def test_pmf_grid_subset_is_seeded_and_rejects_too_many_trials():
    assert build_parameter_grid(trials=5, seed=10) == build_parameter_grid(
        trials=5, seed=10
    )
    with pytest.raises(ValueError, match="between 1 and 20"):
        build_parameter_grid(trials=21)


def test_pmf_tuning_runs_first_grid_trial(monkeypatch):
    import pmf

    monkeypatch.setattr(pmf, "train_epoch", lambda *args: 1.0)
    monkeypatch.setattr(
        pmf,
        "evaluate_ratings",
        lambda *args: {"rmse": 1.0, "mae": 0.5},
    )
    empty_ratings = pd.DataFrame(
        {"user_idx": [], "item_idx": [], "rating": []}
    )

    best, results = tune_pmf_parameters(
        empty_ratings,
        empty_ratings,
        num_users=1,
        num_items=1,
        global_mean=3.0,
        device=torch.device("cpu"),
        trials=1,
        epochs=1,
        patience=1,
        seed=42,
    )

    assert len(results) == 1
    assert best["best_epoch"] == 1
    assert best["val_rmse"] == 1.0
    assert best["params"]["regularization"] in REGULARIZATION_VALUES


def test_cdl_builds_text_features_and_trains_joint_objective():
    documents = {
        0: "alpha beta",
        1: "beta gamma",
        2: "alpha gamma",
    }
    features, vocabulary = make_item_features(
        documents, num_items=3, max_features=10, min_df=1
    )
    assert features.shape == (3, len(vocabulary))
    assert features.shape[1] >= 3

    ratings = small_ratings()
    model = CDLModel(
        num_users=2,
        num_items=3,
        factors=4,
        hidden_dim=5,
        global_mean=3.5,
        content_features=features,
        dropout=0.1,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = train_cdl_epoch(
        model,
        optimizer,
        ratings,
        {
            "batch_size": 2,
            "content_weight": 0.01,
            "alignment_weight": 0.1,
        },
        np.random.default_rng(7),
        torch.device("cpu"),
    )
    predictions = model(torch.tensor([0, 1]), torch.tensor([0, 2]))

    assert np.isfinite(loss)
    assert predictions.shape == (2,)
    assert torch.isfinite(predictions).all()


def test_cdl_rejects_review_ids_outside_the_dataset():
    with pytest.raises(ValueError, match="outside"):
        make_item_features({3: "text"}, num_items=3, max_features=10, min_df=1)


def test_dedicated_comparison_runner_contains_only_pmf_and_cdl():
    assert set(MODEL_SCRIPTS) == {"pmf", "cdl"}
    assert all(path.parent == DEEPCONN_DIR for path in MODEL_SCRIPTS.values())
