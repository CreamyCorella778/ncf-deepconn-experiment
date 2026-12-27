"""Tune and train Probabilistic Matrix Factorization on Amazon Books or Yelp."""

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
NCF_DIR = SCRIPT_DIR.parent / "NCF"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(NCF_DIR) not in sys.path:
    sys.path.insert(0, str(NCF_DIR))

from baseline_utils import (
    evaluate_ranking,
    evaluate_ratings,
    evaluation_metadata,
    load_dataset_splits,
    prepare_ranking_evaluation,
    save_id_mappings,
)
from src.utils import get_device, set_seed

LATENT_FACTORS = (25, 50, 100, 150, 200)
REGULARIZATION_VALUES = (0.001, 0.01, 0.1, 1.0)
DEFAULT_TRIALS = len(LATENT_FACTORS) * len(REGULARIZATION_VALUES)
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_BATCH_SIZE = 512


class PMFModel(nn.Module):
    def __init__(self, num_users, num_items, factors, global_mean):
        super().__init__()
        self.user_embeddings = nn.Embedding(num_users, factors)
        self.item_embeddings = nn.Embedding(num_items, factors)
        self.user_biases = nn.Embedding(num_users, 1)
        self.item_biases = nn.Embedding(num_items, 1)
        self.register_buffer("global_mean", torch.tensor(float(global_mean)))
        nn.init.normal_(self.user_embeddings.weight, std=0.01)
        nn.init.normal_(self.item_embeddings.weight, std=0.01)
        nn.init.zeros_(self.user_biases.weight)
        nn.init.zeros_(self.item_biases.weight)

    def forward(self, users, items):
        interaction = (
            self.user_embeddings(users) * self.item_embeddings(items)
        ).sum(dim=-1)
        return (
            self.global_mean
            + self.user_biases(users).squeeze(-1)
            + self.item_biases(items).squeeze(-1)
            + interaction
        )


def train_epoch(model, optimizer, ratings, params, rng, device):
    users = ratings["user_idx"].to_numpy(dtype=np.int64, copy=False)
    items = ratings["item_idx"].to_numpy(dtype=np.int64, copy=False)
    values = ratings["rating"].to_numpy(dtype=np.float32, copy=False)
    order = rng.permutation(len(ratings))
    total_loss = 0.0
    model.train()
    for start in range(0, len(order), params["batch_size"]):
        rows = order[start : start + params["batch_size"]]
        user_tensor = torch.as_tensor(users[rows], dtype=torch.long, device=device)
        item_tensor = torch.as_tensor(items[rows], dtype=torch.long, device=device)
        rating_tensor = torch.as_tensor(
            values[rows], dtype=torch.float32, device=device
        )
        loss = torch.mean((model(user_tensor, item_tensor) - rating_tensor).square())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(rows)
    return total_loss / len(ratings)


def build_parameter_grid(trials=DEFAULT_TRIALS, seed=42):
    if not 1 <= trials <= DEFAULT_TRIALS:
        raise ValueError(f"trials must be between 1 and {DEFAULT_TRIALS}.")
    grid = [
        {
            "factors": factors,
            "regularization": regularization,
            "lr": DEFAULT_LEARNING_RATE,
            "batch_size": DEFAULT_BATCH_SIZE,
        }
        for factors, regularization in itertools.product(
            LATENT_FACTORS, REGULARIZATION_VALUES
        )
    ]
    if trials == len(grid):
        return grid
    chosen = np.random.default_rng(seed).permutation(len(grid))[:trials]
    return [grid[int(index)] for index in chosen]


def tune_parameters(
    train,
    validation,
    num_users,
    num_items,
    global_mean,
    device,
    trials,
    epochs,
    patience,
    seed,
):
    parameter_grid = build_parameter_grid(trials, seed)
    results = []
    best = None
    for trial, params in enumerate(parameter_grid, start=1):
        set_seed(seed)
        model = PMFModel(num_users, num_items, params["factors"], global_mean).to(
            device
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=params["lr"],
            weight_decay=params["regularization"],
        )
        train_rng = np.random.default_rng(seed)
        best_rmse = math.inf
        best_mae = math.inf
        best_epoch = 0
        stale_epochs = 0
        print(f"\n[Tuning] Trial {trial}/{trials}: {params}")
        for epoch in range(1, epochs + 1):
            loss = train_epoch(model, optimizer, train, params, train_rng, device)
            metrics = evaluate_ratings(model, validation, device)
            print(
                f"Epoch {epoch:>3} | PMF loss={loss:.4f} "
                f"| Val RMSE={metrics['rmse']:.4f} | Val MAE={metrics['mae']:.4f}"
            )
            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                best_mae = metrics["mae"]
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break
        result = {
            "trial": trial,
            "params": params,
            "best_epoch": best_epoch,
            "val_rmse": best_rmse,
            "val_mae": best_mae,
        }
        results.append(result)
        if best is None or best_rmse < best["val_rmse"]:
            best = result
    return best, results


def train_final_model(
    train,
    validation,
    params,
    best_epoch,
    num_users,
    num_items,
    device,
    seed,
):
    ratings = pd.concat([train, validation], ignore_index=True)
    global_mean = float(ratings["rating"].mean())
    set_seed(seed)
    model = PMFModel(num_users, num_items, params["factors"], global_mean).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["regularization"],
    )
    rng = np.random.default_rng(seed)
    for epoch in range(1, best_epoch + 1):
        loss = train_epoch(model, optimizer, ratings, params, rng, device)
        print(f"[Final training] Epoch {epoch}/{best_epoch} | PMF loss={loss:.4f}")
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Tune and train PMF on Amazon Books or Yelp."
    )
    parser.add_argument(
        "--dataset",
        choices=("amazon", "amazon-books", "amazon_books", "yelp"),
        required=True,
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ratings-file", default="ratings.dat")
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help=(
            f"Grid configurations to evaluate (default: all {DEFAULT_TRIALS}; "
            "choose 1-19 for a seeded subset)."
        ),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-seed", type=int, default=42)
    parser.add_argument("--positive-threshold", type=float, default=4.0)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Defaults to results/<dataset>/pmf."
    )
    parser.add_argument("--test-negatives-file", type=Path)
    args = parser.parse_args()
    if not 1 <= args.trials <= DEFAULT_TRIALS:
        parser.error(f"--trials must be between 1 and {DEFAULT_TRIALS}.")
    if args.epochs < 1 or args.patience < 1:
        parser.error("--epochs and --patience must be positive.")
    if not 1.0 <= args.positive_threshold <= 5.0:
        parser.error("--positive-threshold must be in [1, 5].")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested, but CUDA is unavailable.")

    experiment = load_dataset_splits(
        args.dataset, args.data_dir, args.ratings_file, args.seed
    )
    output_dir = args.output_dir or (
        SCRIPT_DIR / "results" / experiment["dataset"] / "pmf"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    train, validation, test = (
        experiment["train"],
        experiment["validation"],
        experiment["test"],
    )
    device = get_device(args.device)
    negatives_file = args.test_negatives_file or output_dir / "test_negatives.json"
    seen_index, test_positives, test_negatives = prepare_ranking_evaluation(
        experiment,
        args.positive_threshold,
        args.negative_seed,
        negatives_file,
    )
    print(
        f"Dataset={experiment['dataset']} PMF: {len(train):,} train ratings, "
        f"{len(validation):,} validation ratings, {len(test):,} test ratings; "
        f"device={device}"
    )

    best, trial_results = tune_parameters(
        train,
        validation,
        experiment["num_users"],
        experiment["num_items"],
        float(train["rating"].mean()),
        device,
        args.trials,
        args.epochs,
        args.patience,
        args.seed,
    )
    model = train_final_model(
        train,
        validation,
        best["params"],
        best["best_epoch"],
        experiment["num_users"],
        experiment["num_items"],
        device,
        args.seed,
    )
    rating_metrics = evaluate_ratings(model, test, device)
    ranking_metrics = evaluate_ranking(
        model, test_positives, test_negatives, seen_index, device
    )
    metrics = {
        **rating_metrics,
        "hr@10": ranking_metrics["hr@10"],
        "ndcg@10": ranking_metrics["ndcg@10"],
    }
    checkpoint_path = output_dir / "pmf_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_users": experiment["num_users"],
            "num_items": experiment["num_items"],
            "model_params": {"factors": best["params"]["factors"]},
            "training_params": best["params"],
            "epochs": best["best_epoch"],
        },
        checkpoint_path,
    )
    pd.DataFrame(
        [
            {
                "trial": result["trial"],
                **result["params"],
                "best_epoch": result["best_epoch"],
                "val_rmse": result["val_rmse"],
                "val_mae": result["val_mae"],
            }
            for result in trial_results
        ]
    ).to_csv(output_dir / "tuning_results.csv", index=False)
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                **evaluation_metadata(
                    experiment,
                    args.positive_threshold,
                    args.negative_seed,
                    test_positives,
                    test_negatives,
                ),
                "model": "pmf",
                "selected_trial": best["trial"],
                "best_params": best["params"],
                "best_epoch": best["best_epoch"],
                "best_validation_rmse": best["val_rmse"],
                "best_validation_mae": best["val_mae"],
                "metrics": metrics,
                "checkpoint": str(checkpoint_path.resolve()),
                "test_negatives_file": str(Path(negatives_file).resolve()),
            },
            file,
            indent=2,
        )
    save_id_mappings(experiment, output_dir)
    print(
        f"[Selected] {best['params']}, best epoch={best['best_epoch']}, "
        f"validation RMSE={best['val_rmse']:.4f}"
    )
    print(
        f"[Test] RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, "
        f"HR@10={metrics['hr@10']:.4f}, NDCG@10={metrics['ndcg@10']:.4f}"
    )
    print(f"Saved PMF results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
