"""Tune and train BPR on MovieLens, Amazon Books, or Yelp."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from baseline_utils import (
    build_train_validation_seen_index,
    default_positive_threshold,
    evaluate_ranking,
    evaluation_metadata,
    get_or_create_negative_samples,
    load_dataset_splits,
    prepare_ranking_evaluation,
    ranking_positives,
    save_id_mappings,
)
from src.utils import get_device, set_seed


class BPRModel(nn.Module):
    def __init__(self, num_users, num_items, factors):
        super().__init__()
        self.user_embeddings = nn.Embedding(num_users, factors)
        self.item_embeddings = nn.Embedding(num_items, factors)
        nn.init.normal_(self.user_embeddings.weight, std=0.01)
        nn.init.normal_(self.item_embeddings.weight, std=0.01)

    def forward(self, users, items):
        return (self.user_embeddings(users) * self.item_embeddings(items)).sum(
            dim=-1
        )

    def pairwise_loss(self, users, positive_items, negative_items):
        positive_scores = self(users, positive_items)
        negative_scores = self(users, negative_items)
        return -F.logsigmoid(positive_scores - negative_scores).mean()


def build_seen_items_by_user(ratings, num_users):
    seen = [set() for _ in range(num_users)]
    users = ratings["user_idx"].to_numpy(dtype=np.int64, copy=False)
    items = ratings["item_idx"].to_numpy(dtype=np.int64, copy=False)
    for user, item in zip(users, items):
        seen[int(user)].add(int(item))
    return seen


def sample_negative_items(users, seen_items_by_user, num_items, rng):
    if any(len(seen_items_by_user[int(user)]) >= num_items for user in users):
        raise ValueError("A training user has no unseen items for BPR negatives.")
    negatives = rng.integers(0, num_items, size=len(users), dtype=np.int64)
    invalid = np.fromiter(
        (
            int(item) in seen_items_by_user[int(user)]
            for user, item in zip(users, negatives)
        ),
        dtype=np.bool_,
        count=len(users),
    )
    while invalid.any():
        negatives[invalid] = rng.integers(
            0, num_items, size=int(invalid.sum()), dtype=np.int64
        )
        invalid = np.fromiter(
            (
                int(item) in seen_items_by_user[int(user)]
                for user, item in zip(users, negatives)
            ),
            dtype=np.bool_,
            count=len(users),
        )
    return negatives


def train_epoch(
    model,
    optimizer,
    positives,
    seen_items_by_user,
    params,
    rng,
    device,
):
    users = positives["user_idx"].to_numpy(dtype=np.int64, copy=False)
    items = positives["item_idx"].to_numpy(dtype=np.int64, copy=False)
    repeated = np.repeat(np.arange(len(users)), params["negative_ratio"])
    order = rng.permutation(repeated)
    total_loss = 0.0
    total_examples = 0

    model.train()
    for start in range(0, len(order), params["batch_size"]):
        sample_rows = order[start : start + params["batch_size"]]
        batch_users = users[sample_rows]
        positive_items = items[sample_rows]
        negative_items = sample_negative_items(
            batch_users,
            seen_items_by_user,
            model.item_embeddings.num_embeddings,
            rng,
        )
        user_tensor = torch.as_tensor(batch_users, dtype=torch.long, device=device)
        positive_tensor = torch.as_tensor(
            positive_items, dtype=torch.long, device=device
        )
        negative_tensor = torch.as_tensor(
            negative_items, dtype=torch.long, device=device
        )
        loss = model.pairwise_loss(user_tensor, positive_tensor, negative_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(sample_rows)
        total_examples += len(sample_rows)
    return total_loss / total_examples


def ranking_metrics(
    model,
    positives,
    negatives,
    seen_index,
    device,
):
    return evaluate_ranking(model, positives, negatives, seen_index, device)


def sample_parameters(rng):
    return {
        "factors": int(rng.choice([32, 64, 128])),
        "lr": float(10 ** rng.uniform(math.log10(5e-4), math.log10(1e-2))),
        "weight_decay": float(
            10 ** rng.uniform(math.log10(1e-7), math.log10(1e-3))
        ),
        "batch_size": int(rng.choice([512, 1024, 2048])),
        "negative_ratio": int(rng.choice([1, 2])),
    }


def tune_parameters(
    train,
    validation,
    validation_negatives,
    seen_items_by_user,
    validation_seen_index,
    num_users,
    num_items,
    device,
    trials,
    epochs,
    patience,
    seed,
):
    search_rng = np.random.default_rng(seed)
    results = []
    best = None
    for trial in range(1, trials + 1):
        params = sample_parameters(search_rng)
        set_seed(seed)
        train_rng = np.random.default_rng(seed)
        model = BPRModel(num_users, num_items, params["factors"]).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=params["lr"],
            weight_decay=params["weight_decay"],
        )
        best_ndcg = -1.0
        best_epoch = 0
        best_hr = 0.0
        stale_epochs = 0
        print(f"\n[Tuning] Trial {trial}/{trials}: {params}")
        for epoch in range(1, epochs + 1):
            loss = train_epoch(
                model,
                optimizer,
                train,
                seen_items_by_user,
                params,
                train_rng,
                device,
            )
            metrics = ranking_metrics(
                model,
                validation,
                validation_negatives,
                validation_seen_index,
                device,
            )
            ndcg = metrics["ndcg@10"]
            print(
                f"Epoch {epoch:>3} | BPR loss={loss:.4f} "
                f"| HR@10={metrics['hr@10']:.4f} "
                f"| NDCG@10={ndcg:.4f}"
            )
            if ndcg > best_ndcg:
                best_ndcg = ndcg
                best_epoch = epoch
                best_hr = metrics["hr@10"]
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break
        result = {
            "trial": trial,
            "params": params,
            "best_epoch": best_epoch,
            "val_hr@10": best_hr,
            "val_ndcg@10": best_ndcg,
        }
        results.append(result)
        if best is None or best_ndcg > best["val_ndcg@10"]:
            best = result
    return best, results


def train_final_model(
    train,
    validation,
    seen_items_by_user,
    params,
    best_epoch,
    num_users,
    num_items,
    device,
    seed,
):
    set_seed(seed)
    final_positives = pd.concat([train, validation], ignore_index=True)
    rng = np.random.default_rng(seed)
    model = BPRModel(num_users, num_items, params["factors"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    for epoch in range(1, best_epoch + 1):
        loss = train_epoch(
            model,
            optimizer,
            final_positives,
            seen_items_by_user,
            params,
            rng,
            device,
        )
        print(
            f"[Final training] Epoch {epoch}/{best_epoch} | BPR loss={loss:.4f}"
        )
    return model


@torch.no_grad()
def predict_scores(model, frame, device, batch_size=8192):
    model.eval()
    scores = []
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start : start + batch_size]
        users = torch.as_tensor(
            batch["user_idx"].to_numpy(dtype=np.int64, copy=True),
            dtype=torch.long,
            device=device,
        )
        items = torch.as_tensor(
            batch["item_idx"].to_numpy(dtype=np.int64, copy=True),
            dtype=torch.long,
            device=device,
        )
        scores.append(model(users, items).cpu().numpy())
    return np.concatenate(scores)


def fit_score_calibration(model, training_ratings, device):
    scores = predict_scores(model, training_ratings, device).astype(np.float64)
    ratings = training_ratings["rating"].to_numpy(dtype=np.float64, copy=False)
    score_mean = float(scores.mean())
    rating_mean = float(ratings.mean())
    centered_scores = scores - score_mean
    variance = float(np.dot(centered_scores, centered_scores))
    slope = (
        float(np.dot(centered_scores, ratings - rating_mean) / variance)
        if variance > 1e-12
        else 0.0
    )
    return {"slope": slope, "intercept": rating_mean - slope * score_mean}


def evaluate_calibrated_ratings(model, frame, calibration, device):
    scores = predict_scores(model, frame, device)
    predicted = np.clip(
        calibration["slope"] * scores + calibration["intercept"], 1.0, 5.0
    )
    actual = frame["rating"].to_numpy(dtype=np.float32, copy=False)
    errors = predicted - actual
    return {
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mae": float(np.mean(np.abs(errors))),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Tune and train BPR on MovieLens, Amazon Books, or Yelp."
    )
    parser.add_argument(
        "--dataset",
        choices=("movielens", "amazon", "amazon-books", "amazon_books", "yelp"),
        default="movielens",
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ratings-file", default="ratings.dat")
    parser.add_argument("--positive-threshold", type=float)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-seed", type=int, default=42)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Defaults to results/<dataset>/bpr."
    )
    parser.add_argument(
        "--test-negatives-file",
        type=Path,
        help="Shared JSON file containing the fixed 100 negative items per user.",
    )
    parser.add_argument(
        "--validation-negatives-file",
        type=Path,
        help="Optional shared JSON file for validation ranking negatives.",
    )
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("--trials, --epochs, and --patience must be positive.")
    if args.positive_threshold is not None and not (
        1.0 <= args.positive_threshold <= 5.0
    ):
        parser.error("--positive-threshold must be in [1, 5].")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested, but CUDA is unavailable.")

    experiment = load_dataset_splits(
        args.dataset, args.data_dir, args.ratings_file, args.seed
    )
    positive_threshold = (
        args.positive_threshold
        if args.positive_threshold is not None
        else default_positive_threshold(experiment["dataset"])
    )
    output_dir = args.output_dir or (
        SCRIPT_DIR / "results" / experiment["dataset"] / "bpr"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df = experiment["train"]
    validation_df = experiment["validation"]
    test_df = experiment["test"]
    train_positives = train_df.loc[
        train_df["rating"] >= positive_threshold
    ].reset_index(drop=True)
    validation_positives = ranking_positives(
        validation_df, positive_threshold, args.seed + 1
    )
    if train_positives.empty:
        raise ValueError(
            f"No training ratings meet positive threshold {positive_threshold:g}."
        )
    num_users, num_items = experiment["num_users"], experiment["num_items"]
    device = get_device(args.device)
    test_negatives_file = args.test_negatives_file or (
        output_dir / "test_negatives.json"
    )
    seen_index, test_positives, test_negatives = prepare_ranking_evaluation(
        experiment,
        positive_threshold,
        args.negative_seed,
        test_negatives_file,
    )
    validation_negatives_file = args.validation_negatives_file or (
        output_dir / "validation_negatives_train_val.json"
    )
    validation_seen_index = build_train_validation_seen_index(experiment)
    validation_negatives = get_or_create_negative_samples(
        validation_positives,
        validation_seen_index,
        args.negative_seed + 1,
        validation_negatives_file,
    )
    # Test items must never be visible during training or negative sampling.
    all_interactions = pd.concat(
        [train_df, validation_df], ignore_index=True
    )
    seen_items_by_user = build_seen_items_by_user(all_interactions, num_users)
    print(
        f"Dataset={experiment['dataset']} BPR: "
        f"{len(train_positives):,} train positives, "
        f"{len(validation_positives):,} validation ranking positives, "
        f"{len(test_positives):,} test ranking positives; "
        f"threshold >= {positive_threshold:g}, device={device}"
    )

    best, trial_results = tune_parameters(
        train_positives,
        validation_positives,
        validation_negatives,
        seen_items_by_user,
        validation_seen_index,
        num_users,
        num_items,
        device,
        args.trials,
        args.epochs,
        args.patience,
        args.seed,
    )
    best_params = best["params"]
    checkpoint_path = output_dir / "bpr_model.pt"
    validation_train_positives = validation_df.loc[
        validation_df["rating"] >= positive_threshold
    ].reset_index(drop=True)
    model = train_final_model(
        train_positives,
        validation_train_positives,
        seen_items_by_user,
        best_params,
        best["best_epoch"],
        num_users,
        num_items,
        device,
        args.seed,
    )
    calibration_ratings = pd.concat(
        [train_df, validation_df], ignore_index=True
    )
    score_calibration = fit_score_calibration(
        model, calibration_ratings, device
    )
    rating_metrics = evaluate_calibrated_ratings(
        model, test_df, score_calibration, device
    )
    ranking_metrics = evaluate_ranking(
        model, test_positives, test_negatives, seen_index, device
    )
    metrics = {
        **rating_metrics,
        "hr@10": ranking_metrics["hr@10"],
        "ndcg@10": ranking_metrics["ndcg@10"],
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_users": num_users,
            "num_items": num_items,
            "factors": best_params["factors"],
            "positive_threshold": positive_threshold,
            "training_params": best_params,
            "score_calibration": score_calibration,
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
                "val_hr@10": result["val_hr@10"],
                "val_ndcg@10": result["val_ndcg@10"],
            }
            for result in trial_results
        ]
    ).to_csv(output_dir / "tuning_results.csv", index=False)
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                **evaluation_metadata(
                    experiment,
                    positive_threshold,
                    args.negative_seed,
                    test_positives,
                    test_negatives,
                    validation_negatives,
                ),
                "model": "bpr",
                "positive_threshold": positive_threshold,
                "selected_trial": best["trial"],
                "best_params": best_params,
                "best_epoch": best["best_epoch"],
                "best_validation_hr@10": best["val_hr@10"],
                "best_validation_ndcg@10": best["val_ndcg@10"],
                "score_calibration": score_calibration,
                "metrics": metrics,
                "checkpoint": str(checkpoint_path.resolve()),
                "test_negatives_file": str(
                    Path(test_negatives_file).resolve()
                ),
            },
            file,
            indent=2,
        )
    save_id_mappings(experiment, output_dir)
    print(
        f"[Selected] {best_params}, best epoch={best['best_epoch']}, "
        f"validation NDCG@10={best['val_ndcg@10']:.4f}"
    )
    print(
        f"[Test] RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, "
        f"HR@10={metrics['hr@10']:.4f}, NDCG@10={metrics['ndcg@10']:.4f}"
    )
    print(f"Saved BPR results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
