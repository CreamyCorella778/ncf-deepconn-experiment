import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "baselines-verification" / "NCF"
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

from baseline_utils import (
    NEGATIVES_PER_POSITIVE,
    build_seen_items_index,
    evaluation_metadata,
    build_train_validation_seen_index,
    default_positive_threshold,
    evaluate_ranking,
    get_or_create_negative_samples,
    ranking_positives,
    split_by_user,
)
from itemknn import ItemKNN
from models.ncf import GMFModel, MLPModel, NCFModel
import movielens
from movielens import pretrain_branches, sample_ncf_training_frame, sample_parameters


class ConstantScorer(torch.nn.Module):
    def forward(self, users, items):
        return torch.zeros_like(users, dtype=torch.float32)


def test_ranking_uses_one_positive_and_100_shared_unseen_items(tmp_path):
    test = pd.DataFrame(
        {
            "user_idx": [0, 0, 1, 1],
            "item_idx": [4, 5, 14, 15],
            "rating": [5.0, 4.0, 2.0, 5.0],
        }
    )
    train = pd.DataFrame(
        {
            "user_idx": [0, 0, 1, 1],
            "item_idx": [0, 1, 10, 11],
            "rating": [4.0, 3.0, 4.0, 2.0],
        }
    )
    validation = pd.DataFrame(
        {
            "user_idx": [0, 1],
            "item_idx": [2, 12],
            "rating": [4.0, 4.0],
        }
    )
    positives = ranking_positives(test, positive_threshold=4.0, seed=17)
    assert positives["user_idx"].tolist() == [0, 1]

    seen_index = build_seen_items_index(
        [train, validation, test], num_users=2, num_items=150
    )
    negative_path = tmp_path / "test_negatives.json"
    negatives = get_or_create_negative_samples(
        positives, seen_index, seed=23, path=negative_path
    )
    assert negative_path.is_file()
    assert set(negatives) == {0, 1}
    for user_id, items in negatives.items():
        assert len(items) == NEGATIVES_PER_POSITIVE
        assert len(set(items)) == NEGATIVES_PER_POSITIVE
        assert not set(items).intersection(seen_index.for_user(user_id))

    metrics = evaluate_ranking(
        ConstantScorer(),
        positives,
        negatives,
        seen_index,
        torch.device("cpu"),
    )
    assert metrics["negatives_per_positive"] == 100
    assert metrics["users"] == 2


def test_existing_negative_file_must_match_seed_and_current_data(tmp_path):
    positives = pd.DataFrame({"user_idx": [0], "item_idx": [5]})
    seen = pd.DataFrame(
        {
            "user_idx": [0, 0, 0],
            "item_idx": [1, 2, 5],
            "rating": [4.0, 3.0, 5.0],
        }
    )
    seen_index = build_seen_items_index([seen], num_users=1, num_items=150)
    path = tmp_path / "test_negatives.json"
    get_or_create_negative_samples(positives, seen_index, seed=1, path=path)

    with pytest.raises(ValueError, match="do not match seed"):
        get_or_create_negative_samples(positives, seen_index, seed=2, path=path)


def test_evaluation_metadata_allows_rating_models_without_validation_negatives():
    experiment = {
        "dataset": "amazon",
        "data_dir": Path("/tmp/amazon"),
        "seed": 42,
        "split_signature": "split",
        "num_users": 2,
        "num_items": 3,
        "train": pd.DataFrame({"user_idx": [0], "item_idx": [0], "rating": [4.0]}),
        "validation": pd.DataFrame({"user_idx": [0], "item_idx": [1], "rating": [5.0]}),
        "test": pd.DataFrame({"user_idx": [1], "item_idx": [2], "rating": [3.0]}),
    }
    positives = pd.DataFrame({"user_idx": [1], "item_idx": [2]})
    negatives = {1: [0]}

    metadata = evaluation_metadata(
        experiment,
        positive_threshold=4.0,
        negative_seed=42,
        positives=positives,
        negatives=negatives,
    )

    assert metadata["validation_negative_samples_signature"] is None


def test_validation_negatives_use_only_train_and_validation_interactions():
    experiment = {
        "train": pd.DataFrame(
            {"user_idx": [0], "item_idx": [0], "rating": [5.0]}
        ),
        "validation": pd.DataFrame(
            {"user_idx": [0, 0], "item_idx": [1, 2], "rating": [5.0, 3.0]}
        ),
        "test": pd.DataFrame(
            {"user_idx": [0], "item_idx": [3], "rating": [5.0]}
        ),
        "num_users": 1,
        "num_items": 150,
    }
    seen_index = build_train_validation_seen_index(experiment)
    positives = pd.DataFrame({"user_idx": [0], "item_idx": [1]})
    negatives = get_or_create_negative_samples(
        positives, seen_index, seed=13
    )

    assert set(seen_index.for_user(0)) == {0, 1, 2}
    assert 3 not in seen_index.for_user(0)
    assert 1 not in negatives[0]
    assert len(negatives[0]) == NEGATIVES_PER_POSITIVE


def test_ncf_samples_four_unseen_binary_negatives_per_positive():
    positives = pd.DataFrame(
        {"user_idx": [0, 0], "item_idx": [0, 1], "rating": [5.0, 4.0]}
    )
    seen_items = [{0, 1, 2}, set()]

    sampled = sample_ncf_training_frame(
        positives, seen_items, num_items=30, seed=7
    )

    assert len(sampled) == 10
    assert sampled["rating"].value_counts().to_dict() == {0.0: 8, 1.0: 2}
    assert set(sampled["rating"].unique()) == {0.0, 1.0}
    assert not set(sampled.loc[sampled.rating == 0.0, "item_idx"]).intersection(
        seen_items[0]
    )
    assert sample_ncf_training_frame(
        positives, seen_items, num_items=30, seed=7
    ).equals(sampled)
    assert not sample_ncf_training_frame(
        positives, seen_items, num_items=30, seed=8
    ).equals(sampled)


def test_ncf_parameter_search_uses_zero_dropout_and_sgd_learning_rates():
    params = sample_parameters(np.random.default_rng(42))

    assert params["dropout"] == 0.0
    assert params["lr"] in {0.01, 0.05}


def test_movielens_split_holds_out_latest_and_second_latest_timestamps():
    ratings = pd.DataFrame(
        {
            "user_idx": [0, 0, 0, 1, 1, 1],
            "item_idx": [3, 1, 2, 5, 4, 6],
            "rating": [3.0, 4.0, 5.0, 2.0, 3.0, 5.0],
            "timestamp": [30, 10, 20, 300, 100, 200],
        }
    )

    train, validation, test = split_by_user(ratings)

    assert test.sort_values("user_idx")["item_idx"].tolist() == [3, 5]
    assert validation.sort_values("user_idx")["item_idx"].tolist() == [2, 6]
    assert train.groupby("user_idx").size().to_dict() == {0: 1, 1: 1}


def test_dataset_defaults_make_all_movielens_ratings_positive():
    assert default_positive_threshold("movielens") == 1.0
    assert default_positive_threshold("amazon-books") == 4.0
    assert default_positive_threshold("yelp") == 4.0


def test_neumf_loads_weighted_gmf_and_mlp_pretraining():
    gmf = GMFModel(num_users=2, num_items=3, gmf_dim=2)
    mlp = MLPModel(num_users=2, num_items=3, mlp_dims=(4, 2))
    model = NCFModel(num_users=2, num_items=3, gmf_dim=2, mlp_dims=(4, 2))
    with torch.no_grad():
        gmf.output.weight.fill_(2.0)
        gmf.output.bias.fill_(4.0)
        mlp.output.weight.fill_(6.0)
        mlp.output.bias.fill_(8.0)

    model.load_pretrained(gmf, mlp, alpha=0.5)

    torch.testing.assert_close(
        model.final.weight, torch.tensor([[1.0, 1.0, 3.0, 3.0]])
    )
    torch.testing.assert_close(model.final.bias, torch.tensor([6.0]))


def test_pretraining_early_stops_each_branch_and_restores_best_epochs(monkeypatch):
    evaluations = {"GMF": 0, "MLP": 0}
    best_states = {}

    def fake_evaluate_ranking(model, *args):
        branch = "GMF" if isinstance(model, GMFModel) else "MLP"
        evaluations[branch] += 1
        if evaluations[branch] == 1:
            best_states[branch] = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
        return {"ndcg@10": 0.5, "hr@10": 0.5}

    monkeypatch.setattr(movielens, "evaluate_ranking", fake_evaluate_ranking)
    positives = pd.DataFrame(
        {"user_idx": [0], "item_idx": [0], "rating": [1.0]}
    )
    params = {
        "gmf_dim": 2,
        "mlp_dims": (4, 2),
        "dropout": 0.0,
        "weight_decay": 0.0,
        "batch_size": 5,
    }

    gmf, mlp, best_epochs = pretrain_branches(
        positives,
        [{0}],
        10,
        params,
        1,
        torch.device("cpu"),
        seed=3,
        epochs=5,
        validation_positives=pd.DataFrame(
            {"user_idx": [0], "item_idx": [1]}
        ),
        validation_negatives={0: [2]},
        seen_index=object(),
        patience=2,
    )

    assert isinstance(gmf, GMFModel)
    assert isinstance(mlp, MLPModel)
    assert best_epochs == {"GMF": 1, "MLP": 1}
    assert evaluations == {"GMF": 3, "MLP": 3}
    for model, branch in ((gmf, "GMF"), (mlp, "MLP")):
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, best_states[branch][key])

    _, _, final_epochs = pretrain_branches(
        positives,
        [{0}],
        10,
        params,
        1,
        torch.device("cpu"),
        seed=3,
        epochs=(1, 3),
    )
    assert final_epochs == {"GMF": 1, "MLP": 3}


def test_itemknn_ranking_scores_use_positive_binary_interactions():
    ratings = pd.DataFrame(
        {
            "user_idx": [0, 0, 1, 1],
            "item_idx": [0, 1, 0, 2],
            "rating": [5.0, 2.0, 5.0, 5.0],
        }
    )
    model = ItemKNN(num_users=2, num_items=3).fit(
        ratings, positive_threshold=4.0
    )
    model.predict(
        pd.DataFrame({"user_idx": [0], "item_idx": [2], "rating": [5.0]}),
        neighbors=2,
        shrinkage=0.0,
        min_common=1,
    )
    users = torch.tensor([0, 0], dtype=torch.long)
    items = torch.tensor([2, 1], dtype=torch.long)
    scores = model(users, items)

    assert scores[0] > scores[1]
