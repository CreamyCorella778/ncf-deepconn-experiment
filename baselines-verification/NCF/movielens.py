"""Tune and train NCF on MovieLens, Amazon Books, or Yelp."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from models.ncf import NCFModel
from src.dataset import NCFDataset
from src.metrics import evaluate_rmse_mae
from src.train import fit, train_one_epoch
from src.utils import get_device, set_seed
from baseline_utils import (
    evaluate_ranking,
    evaluate_ratings,
    evaluation_metadata,
    load_dataset_splits,
    prepare_ranking_evaluation,
    save_id_mappings,
)


def sample_parameters(rng):
    return {
        "lr": float(10 ** rng.uniform(math.log10(1e-4), math.log10(5e-3))),
        "batch_size": int(rng.choice([128, 256, 512])),
        "weight_decay": float(
            10 ** rng.uniform(math.log10(1e-7), math.log10(1e-3))
        ),
        "dropout": float(rng.choice([0.0, 0.1, 0.2, 0.3, 0.4])),
        "gmf_dim": int(rng.choice([16, 32, 64, 128])),
        "mlp_dims": (64, 32, 16),
    }


def make_loader(frame, batch_size, shuffle, device):
    return DataLoader(
        NCFDataset(frame),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def build_model(params, num_users, num_items, device):
    return NCFModel(
        num_users,
        num_items,
        gmf_dim=params["gmf_dim"],
        mlp_dims=tuple(params["mlp_dims"]),
        dropout=params["dropout"],
    ).to(device)


def tune_parameters(
    train_df,
    validation_df,
    num_users,
    num_items,
    device,
    trials,
    epochs,
    patience,
    seed,
):
    rng = np.random.default_rng(seed)
    trial_results = []
    best_result = None

    with tempfile.TemporaryDirectory(prefix="movielens-ncf-") as temp_dir:
        for trial in range(1, trials + 1):
            params = sample_parameters(rng)
            set_seed(seed)
            model = build_model(params, num_users, num_items, device)
            train_loader = make_loader(
                train_df, params["batch_size"], True, device
            )
            validation_loader = make_loader(
                validation_df, params["batch_size"], False, device
            )
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=params["lr"],
                weight_decay=params["weight_decay"],
            )
            checkpoint = Path(temp_dir) / f"trial_{trial}.pt"
            print(f"\n[Tuning] Trial {trial}/{trials}: {params}")
            model, history = fit(
                model,
                train_loader,
                validation_loader,
                optimizer,
                torch.nn.MSELoss(),
                device,
                evaluate_rmse_mae,
                epochs=epochs,
                patience=patience,
                ckpt_path=str(checkpoint),
            )
            best_epoch, _, best_rmse, best_mae = min(
                history, key=lambda epoch_metrics: epoch_metrics[2]
            )
            result = {
                "trial": trial,
                "params": params,
                "best_epoch": best_epoch,
                "val_rmse": best_rmse,
                "val_mae": best_mae,
            }
            trial_results.append(result)
            if best_result is None or best_rmse < best_result["val_rmse"]:
                best_result = result

    return best_result, trial_results


def train_final_model(
    train_df,
    validation_df,
    params,
    best_epoch,
    num_users,
    num_items,
    device,
    seed,
    checkpoint_path,
):
    set_seed(seed)
    final_train_df = pd.concat(
        [train_df, validation_df], ignore_index=True
    )
    train_loader = make_loader(
        final_train_df, params["batch_size"], True, device
    )
    model = build_model(params, num_users, num_items, device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    criterion = torch.nn.MSELoss()

    print(f"\n[Final training] Train + validation rows: {len(final_train_df):,}")
    for epoch in range(1, best_epoch + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        print(f"Epoch {epoch}/{best_epoch} | Train MSE: {loss:.4f}")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_users": num_users,
            "num_items": num_items,
            "model_params": {
                "gmf_dim": params["gmf_dim"],
                "mlp_dims": list(params["mlp_dims"]),
                "dropout": params["dropout"],
            },
            "training_params": {
                key: value
                for key, value in params.items()
                if key != "mlp_dims"
            },
            "epochs": best_epoch,
        },
        checkpoint_path,
    )
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Tune and train NCF on MovieLens, Amazon Books, or Yelp."
    )
    parser.add_argument(
        "--dataset",
        choices=("movielens", "amazon", "amazon-books", "amazon_books", "yelp"),
        default="movielens",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Dataset directory; defaults to ml-1m or the project's processed data.",
    )
    parser.add_argument(
        "--ratings-file",
        default="ratings.dat",
        help="MovieLens ratings filename, relative to --data-dir unless absolute.",
    )
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-seed", type=int, default=42)
    parser.add_argument("--positive-threshold", type=float, default=4.0)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (default: results/<dataset>/ncf).",
    )
    parser.add_argument(
        "--test-negatives-file",
        type=Path,
        help="Shared JSON file containing the fixed 100 negative items per user.",
    )
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("--trials, --epochs, and --patience must be positive.")
    if not 1.0 <= args.positive_threshold <= 5.0:
        parser.error("--positive-threshold must be in [1, 5].")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested, but CUDA is unavailable.")

    experiment = load_dataset_splits(
        args.dataset, args.data_dir, args.ratings_file, args.seed
    )
    output_dir = args.output_dir or (
        SCRIPT_DIR / "results" / experiment["dataset"] / "ncf"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df = experiment["train"]
    validation_df = experiment["validation"]
    test_df = experiment["test"]
    num_users, num_items = experiment["num_users"], experiment["num_items"]
    device = get_device(args.device)
    negatives_file = args.test_negatives_file or output_dir / "test_negatives.json"
    seen_index, ranking_test, test_negatives = prepare_ranking_evaluation(
        experiment,
        args.positive_threshold,
        args.negative_seed,
        negatives_file,
    )
    print(
        f"Dataset={experiment['dataset']} | ratings="
        f"{len(train_df) + len(validation_df) + len(test_df):,} | "
        f"users={num_users:,} | items={num_items:,} | device={device}"
    )
    print(
        f"Split: train={len(train_df):,}, validation={len(validation_df):,}, "
        f"test={len(test_df):,}"
    )

    best_result, trial_results = tune_parameters(
        train_df,
        validation_df,
        num_users,
        num_items,
        device,
        args.trials,
        args.epochs,
        args.patience,
        args.seed,
    )
    best_params = best_result["params"]
    print(
        f"\n[Selected] Trial {best_result['trial']}: "
        f"validation RMSE={best_result['val_rmse']:.4f}, "
        f"epoch={best_result['best_epoch']}"
    )

    checkpoint_path = output_dir / "ncf_model.pt"
    model = train_final_model(
        train_df,
        validation_df,
        best_params,
        best_result["best_epoch"],
        num_users,
        num_items,
        device,
        args.seed,
        checkpoint_path,
    )
    rating_metrics = evaluate_ratings(model, test_df, device)
    ranking_metrics = evaluate_ranking(
        model, ranking_test, test_negatives, seen_index, device
    )
    metrics = {
        **rating_metrics,
        "hr@10": ranking_metrics["hr@10"],
        "ndcg@10": ranking_metrics["ndcg@10"],
    }
    pd.DataFrame(
        [
            {
                "trial": result["trial"],
                **result["params"],
                "mlp_dims": list(result["params"]["mlp_dims"]),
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
                    ranking_test,
                    test_negatives,
                ),
                "model": "ncf",
                "selected_trial": best_result["trial"],
                "best_params": {
                    **best_params,
                    "mlp_dims": list(best_params["mlp_dims"]),
                },
                "best_epoch": best_result["best_epoch"],
                "best_validation_rmse": best_result["val_rmse"],
                "best_validation_mae": best_result["val_mae"],
                "metrics": metrics,
                "checkpoint": str(checkpoint_path.resolve()),
                "test_negatives_file": str(Path(negatives_file).resolve()),
            },
            file,
            indent=2,
        )
    save_id_mappings(experiment, output_dir)
    print(
        f"[Test] RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, "
        f"HR@10={metrics['hr@10']:.4f}, NDCG@10={metrics['ndcg@10']:.4f}"
    )
    print(f"Saved final checkpoint and reports to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
