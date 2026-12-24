"""Tune and train Collaborative Deep Learning on Amazon Books or Yelp."""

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
from sklearn.feature_extraction.text import TfidfVectorizer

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
from src.preprocessing import load_review_pickle
from src.utils import get_device, set_seed


def make_item_features(review_docs, num_items, max_features=2000, min_df=2):
    if max_features < 1 or min_df < 1:
        raise ValueError("max_features and min_df must be positive.")
    docs_by_id = {}
    for raw_id, text in review_docs.items():
        try:
            item_id = int(raw_id)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid item review document ID: {raw_id!r}.") from error
        if not 0 <= item_id < num_items:
            raise ValueError(
                f"Item review document ID {item_id} is outside [0, {num_items})."
            )
        docs_by_id[item_id] = str(text)
    documents = [docs_by_id.get(item_id, "") for item_id in range(num_items)]
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        dtype=np.float32,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    try:
        features = vectorizer.fit_transform(documents).tocsr()
    except ValueError as error:
        raise ValueError(
            "Could not build CDL item features from item_reviews.pkl; "
            "the documents may be empty or have no terms meeting min_df."
        ) from error
    row_sums = np.asarray(features.sum(axis=1)).reshape(-1)
    inverse_sums = np.divide(
        1.0,
        row_sums,
        out=np.zeros_like(row_sums, dtype=np.float32),
        where=row_sums > 0,
    )
    features = features.multiply(inverse_sums[:, None]).tocsr().astype(np.float32)
    return features, vectorizer.vocabulary_


class CDLModel(nn.Module):
    def __init__(
        self,
        num_users,
        num_items,
        factors,
        hidden_dim,
        global_mean,
        content_features,
        dropout,
    ):
        super().__init__()
        self.user_embeddings = nn.Embedding(num_users, factors)
        self.item_embeddings = nn.Embedding(num_items, factors)
        self.user_biases = nn.Embedding(num_users, 1)
        self.item_biases = nn.Embedding(num_items, 1)
        self.encoder_hidden = nn.Linear(content_features.shape[1], hidden_dim)
        self.encoder_latent = nn.Linear(hidden_dim, factors)
        self.decoder_hidden = nn.Linear(factors, hidden_dim)
        self.decoder_output = nn.Linear(hidden_dim, content_features.shape[1])
        self.register_buffer("global_mean", torch.tensor(float(global_mean)))
        self.content_features = content_features
        self.dropout = dropout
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

    def content_objective(self, item_ids):
        unique_items = torch.unique(item_ids)
        feature_rows = self.content_features[
            unique_items.detach().cpu().numpy()
        ].toarray()
        features = torch.as_tensor(
            feature_rows, dtype=torch.float32, device=item_ids.device
        )
        encoder_input = F.dropout(
            features, p=self.dropout, training=self.training
        )
        latent = F.relu(self.encoder_hidden(encoder_input))
        latent = self.encoder_latent(latent)
        reconstruction = self.decoder_output(F.relu(self.decoder_hidden(latent)))
        target = features / features.sum(dim=1, keepdim=True).clamp_min(1e-12)
        reconstruction_loss = -(
            target * F.log_softmax(reconstruction, dim=-1)
        ).sum(dim=-1).mean()
        alignment_loss = F.mse_loss(
            self.item_embeddings(unique_items), latent
        )
        return reconstruction_loss, alignment_loss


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
        rating_loss = torch.mean(
            (model(user_tensor, item_tensor) - rating_tensor).square()
        )
        reconstruction_loss, alignment_loss = model.content_objective(item_tensor)
        loss = (
            rating_loss
            + params["content_weight"] * reconstruction_loss
            + params["alignment_weight"] * alignment_loss
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(rows)
    return total_loss / len(ratings)


def sample_parameters(rng):
    return {
        "factors": int(rng.choice([32, 64])),
        "hidden_dim": int(rng.choice([64, 128])),
        "lr": float(10 ** rng.uniform(math.log10(1e-4), math.log10(2e-3))),
        "weight_decay": float(
            10 ** rng.uniform(math.log10(1e-7), math.log10(1e-3))
        ),
        "batch_size": int(rng.choice([1024, 2048, 4096])),
        "dropout": float(rng.choice([0.0, 0.2, 0.4])),
        "content_weight": float(rng.choice([0.001, 0.01, 0.1])),
        "alignment_weight": float(rng.choice([0.1, 1.0, 10.0])),
    }


def tune_parameters(
    train,
    validation,
    num_users,
    num_items,
    global_mean,
    content_features,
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
        model = CDLModel(
            num_users,
            num_items,
            params["factors"],
            params["hidden_dim"],
            global_mean,
            content_features,
            params["dropout"],
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=params["lr"],
            weight_decay=params["weight_decay"],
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
                f"Epoch {epoch:>3} | CDL loss={loss:.4f} "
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
    content_features,
    device,
    seed,
):
    ratings = pd.concat([train, validation], ignore_index=True)
    global_mean = float(ratings["rating"].mean())
    set_seed(seed)
    model = CDLModel(
        num_users,
        num_items,
        params["factors"],
        params["hidden_dim"],
        global_mean,
        content_features,
        params["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    rng = np.random.default_rng(seed)
    for epoch in range(1, best_epoch + 1):
        loss = train_epoch(model, optimizer, ratings, params, rng, device)
        print(f"[Final training] Epoch {epoch}/{best_epoch} | CDL loss={loss:.4f}")
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Tune and train CDL on Amazon Books or Yelp."
    )
    parser.add_argument(
        "--dataset",
        choices=("amazon", "amazon-books", "amazon_books", "yelp"),
        required=True,
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ratings-file", default="ratings.dat")
    parser.add_argument("--item-reviews-file", default="item_reviews.pkl")
    parser.add_argument("--max-features", type=int, default=2000)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-seed", type=int, default=42)
    parser.add_argument("--positive-threshold", type=float, default=4.0)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Defaults to results/<dataset>/cdl."
    )
    parser.add_argument("--test-negatives-file", type=Path)
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("--trials, --epochs, and --patience must be positive.")
    if not 1.0 <= args.positive_threshold <= 5.0:
        parser.error("--positive-threshold must be in [1, 5].")
    if args.max_features < 1 or args.min_df < 1:
        parser.error("--max-features and --min-df must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested, but CUDA is unavailable.")

    experiment = load_dataset_splits(
        args.dataset, args.data_dir, args.ratings_file, args.seed
    )
    output_dir = args.output_dir or (
        SCRIPT_DIR / "results" / experiment["dataset"] / "cdl"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    item_reviews_path = experiment["data_dir"] / args.item_reviews_file
    if not item_reviews_path.is_file():
        raise FileNotFoundError(
            f"CDL requires item review documents created from training data: "
            f"{item_reviews_path}"
        )
    item_reviews = load_review_pickle(str(item_reviews_path))
    content_features, vocabulary = make_item_features(
        item_reviews,
        experiment["num_items"],
        max_features=args.max_features,
        min_df=args.min_df,
    )
    del item_reviews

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
        f"Dataset={experiment['dataset']} CDL: {len(train):,} train ratings, "
        f"{len(validation):,} validation ratings, {len(test):,} test ratings; "
        f"{content_features.shape[1]:,} item text features, device={device}"
    )

    best, trial_results = tune_parameters(
        train,
        validation,
        experiment["num_users"],
        experiment["num_items"],
        float(train["rating"].mean()),
        content_features,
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
        content_features,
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
    checkpoint_path = output_dir / "cdl_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_users": experiment["num_users"],
            "num_items": experiment["num_items"],
            "model_params": {
                "factors": best["params"]["factors"],
                "hidden_dim": best["params"]["hidden_dim"],
                "dropout": best["params"]["dropout"],
                "feature_dim": content_features.shape[1],
            },
            "training_params": best["params"],
            "feature_vocabulary": vocabulary,
            "max_features": args.max_features,
            "min_df": args.min_df,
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
                "model": "cdl",
                "selected_trial": best["trial"],
                "best_params": best["params"],
                "best_epoch": best["best_epoch"],
                "best_validation_rmse": best["val_rmse"],
                "best_validation_mae": best["val_mae"],
                "content_features": content_features.shape[1],
                "item_reviews_file": str(item_reviews_path.resolve()),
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
    print(f"Saved CDL results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
