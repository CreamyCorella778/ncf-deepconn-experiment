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

from models.ncf import GMFModel, MLPModel, NCFModel
from src.dataset import NCFDataset
from src.utils import get_device, set_seed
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


def sample_parameters(rng):
    gmf_dim = int(rng.choice([32, 64]))
    return {
        "lr": float(rng.choice([1e-2, 5e-2])),
        "batch_size": int(rng.choice([1024, 2048])),
        "weight_decay": float(rng.choice([0.0, 1e-6, 5e-5])),
        "dropout": 0.0,
        "gmf_dim": gmf_dim,
        "mlp_dims": (2 * gmf_dim, gmf_dim, gmf_dim // 2),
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


def pretrain_branches(
    train_positives,
    seen_items_by_user,
    num_items,
    params,
    num_users,
    device,
    seed,
    epochs,
    validation_positives=None,
    validation_negatives=None,
    seen_index=None,
    patience=2,
):
    validation_inputs = (
        validation_positives,
        validation_negatives,
        seen_index,
    )
    if any(value is not None for value in validation_inputs) and not all(
        value is not None for value in validation_inputs
    ):
        raise ValueError(
            "Validation positives, negatives, and seen index must be provided together."
        )
    early_stopping = validation_positives is not None
    if early_stopping and patience < 1:
        raise ValueError("Pretraining patience must be positive.")
    if isinstance(epochs, tuple):
        if early_stopping or len(epochs) != 2:
            raise ValueError(
                "Per-branch epoch counts are only supported without validation."
            )
        epoch_limits = {"GMF": epochs[0], "MLP": epochs[1]}
    else:
        epoch_limits = {"GMF": epochs, "MLP": epochs}
    if any(epoch_count < 1 for epoch_count in epoch_limits.values()):
        raise ValueError("Pretraining epochs must be positive.")

    set_seed(seed)
    gmf_model = GMFModel(num_users, num_items, params["gmf_dim"]).to(device)
    mlp_model = MLPModel(
        num_users,
        num_items,
        tuple(params["mlp_dims"]),
        params["dropout"],
    ).to(device)
    gmf_optimizer = torch.optim.Adam(
        gmf_model.parameters(),
        lr=1e-3,
        weight_decay=params["weight_decay"],
    )
    mlp_optimizer = torch.optim.Adam(
        mlp_model.parameters(),
        lr=1e-3,
        weight_decay=params["weight_decay"],
    )
    criterion = torch.nn.BCEWithLogitsLoss()
    train_rng = np.random.default_rng(seed)
    models = {"GMF": gmf_model, "MLP": mlp_model}
    optimizers = {"GMF": gmf_optimizer, "MLP": mlp_optimizer}
    best_epochs = {name: 0 for name in models}
    best_ndcg = {name: -1.0 for name in models}
    stale_epochs = {name: 0 for name in models}
    best_states = {}
    stopped = {name: False for name in models}

    if early_stopping:
        print(
            "[Pre-training] GMF and MLP separately with Adam; "
            f"max epochs={max(epoch_limits.values())}, patience={patience}."
        )
    else:
        print(
            "[Pre-training] GMF and MLP separately with Adam; "
            f"fixed epochs GMF={epoch_limits['GMF']}, "
            f"MLP={epoch_limits['MLP']}."
        )
    for epoch in range(1, max(epoch_limits.values()) + 1):
        binary_train = sample_ncf_training_frame(
            train_positives,
            seen_items_by_user,
            num_items,
            int(train_rng.integers(0, np.iinfo(np.int64).max)),
            negative_ratio=4,
        )
        train_loader = make_loader(binary_train, params["batch_size"], True, device)
        for name, model in models.items():
            if stopped[name] or epoch > epoch_limits[name]:
                continue
            model.train()
            for users, items, labels in train_loader:
                users = users.to(device)
                items = items.to(device)
                labels = labels.to(device).float()
                loss = criterion(model(users, items), labels)
                optimizers[name].zero_grad()
                loss.backward()
                optimizers[name].step()

            if not early_stopping:
                best_epochs[name] = epoch
                continue

            metrics = evaluate_ranking(
                model,
                validation_positives,
                validation_negatives,
                seen_index,
                device,
            )
            ndcg = metrics["ndcg@10"]
            if ndcg > best_ndcg[name]:
                best_ndcg[name] = ndcg
                best_epochs[name] = epoch
                stale_epochs[name] = 0
                best_states[name] = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            else:
                stale_epochs[name] += 1
                if stale_epochs[name] >= patience:
                    stopped[name] = True
                    print(
                        f"[Pre-training EarlyStop] {name} stopped at epoch "
                        f"{epoch}; best val NDCG@10={best_ndcg[name]:.4f} "
                        f"at epoch {best_epochs[name]}."
                    )

        if early_stopping and all(stopped.values()):
            break

    if early_stopping:
        for name, model in models.items():
            model.load_state_dict(best_states[name])
            print(
                f"[Pre-training] {name} selected epoch={best_epochs[name]}, "
                f"val NDCG@10={best_ndcg[name]:.4f}"
            )

    return gmf_model, mlp_model, best_epochs


def build_seen_items_by_user(ratings, num_users):
    seen = [set() for _ in range(num_users)]
    for user, item in ratings[["user_idx", "item_idx"]].itertuples(
        index=False, name=None
    ):
        seen[int(user)].add(int(item))
    return seen


def sample_ncf_training_frame(
    positive_ratings,
    seen_items_by_user,
    num_items,
    seed,
    negative_ratio=4,
):
    rng = np.random.default_rng(seed)
    users = positive_ratings["user_idx"].to_numpy(dtype=np.int64, copy=False)
    items = positive_ratings["item_idx"].to_numpy(dtype=np.int64, copy=False)
    positive_rows = []
    negative_rows = []

    for user, item in zip(users, items):
        positive_rows.append((int(user), int(item), 1.0))
        seen = seen_items_by_user[int(user)]
        if num_items - len(seen) < negative_ratio:
            raise ValueError(
                f"User {int(user)} has fewer than {negative_ratio} unseen items "
                "for NCF negative sampling."
            )
        sampled_negatives = set(seen)
        for _ in range(negative_ratio):
            negative = int(rng.integers(0, num_items))
            while negative in sampled_negatives:
                negative = int(rng.integers(0, num_items))
            negative_rows.append((int(user), negative, 0.0))
            sampled_negatives.add(negative)

    rows = positive_rows + negative_rows
    rng.shuffle(rows)
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating"]).astype(
        {"user_idx": np.int64, "item_idx": np.int64, "rating": np.float32}
    )


def tune_parameters(
    train_positives,
    validation_positives,
    validation_negatives,
    seen_items_by_user,
    seen_index,
    num_items,
    num_users,
    device,
    trials,
    epochs,
    pretrain_epochs,
    patience,
    seed,
):
    rng = np.random.default_rng(seed)
    trial_results = []
    best_result = None

    with tempfile.TemporaryDirectory(prefix="movielens-ncf-") as temp_dir:
        for trial in range(1, trials + 1):
            params = sample_parameters(rng)
            gmf_model, mlp_model, pretrain_best_epochs = pretrain_branches(
                train_positives,
                seen_items_by_user,
                num_items,
                params,
                num_users,
                device,
                seed + trial,
                pretrain_epochs,
                validation_positives,
                validation_negatives,
                seen_index,
                patience,
            )
            model = build_model(params, num_users, num_items, device)
            model.load_pretrained(gmf_model, mlp_model, alpha=0.5)
            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=params["lr"],
                weight_decay=params["weight_decay"],
            )
            del gmf_model, mlp_model
            checkpoint = Path(temp_dir) / f"trial_{trial}.pt"
            criterion = torch.nn.BCEWithLogitsLoss()
            best_ndcg = -1.0
            best_epoch = 0
            best_hr = 0.0
            stale_epochs = 0
            train_rng = np.random.default_rng(seed)
            print(f"\n[Tuning] Trial {trial}/{trials}: {params}")
            for epoch in range(1, epochs + 1):
                binary_train = sample_ncf_training_frame(
                    train_positives,
                    seen_items_by_user,
                    num_items,
                    int(train_rng.integers(0, np.iinfo(np.int64).max)),
                    negative_ratio=4,
                )
                train_loader = make_loader(
                    binary_train, params["batch_size"], True, device
                )
                model.train()
                total_loss = 0.0
                for users, items, labels in train_loader:
                    users = users.to(device)
                    items = items.to(device)
                    labels = labels.to(device).float()
                    logits = model(users, items)
                    loss = criterion(logits, labels)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()
                    total_loss += loss.item() * len(labels)

                ranking_metrics = evaluate_ranking(
                    model,
                    validation_positives,
                    validation_negatives,
                    seen_index,
                    device,
                )
                ndcg = ranking_metrics["ndcg@10"]
                hr = ranking_metrics["hr@10"]
                print(
                    f"Epoch {epoch:>3} | NCF BCE loss={total_loss / len(binary_train):.4f} "
                    f"| HR@10={hr:.4f} | NDCG@10={ndcg:.4f}"
                )
                if ndcg > best_ndcg:
                    best_ndcg = ndcg
                    best_epoch = epoch
                    best_hr = hr
                    stale_epochs = 0
                    torch.save(model.state_dict(), checkpoint)
                else:
                    stale_epochs += 1
                    if stale_epochs >= patience:
                        print(f"[EarlyStop] Stopped at epoch {epoch}.")
                        break

            model.load_state_dict(torch.load(checkpoint, map_location=device))
            result = {
                "trial": trial,
                "params": params,
                "best_epoch": best_epoch,
                "gmf_pretrain_best_epoch": pretrain_best_epochs["GMF"],
                "mlp_pretrain_best_epoch": pretrain_best_epochs["MLP"],
                "val_hr@10": best_hr,
                "val_ndcg@10": best_ndcg,
            }
            trial_results.append(result)
            if best_result is None or best_ndcg > best_result["val_ndcg@10"]:
                best_result = result

    return best_result, trial_results


def train_final_model(
    train_positives,
    validation_positives,
    seen_items_by_user,
    num_items,
    params,
    best_epoch,
    num_users,
    device,
    seed,
    checkpoint_path,
    pretrain_epochs,
):
    set_seed(seed)
    final_positives = pd.concat(
        [train_positives, validation_positives], ignore_index=True
    )
    print(
        "[Final pre-training] Fixed epochs from tuning: "
        f"GMF={pretrain_epochs[0]}, MLP={pretrain_epochs[1]}."
    )
    gmf_model, mlp_model, final_pretrain_epochs = pretrain_branches(
        final_positives,
        seen_items_by_user,
        num_items,
        params,
        num_users,
        device,
        seed,
        pretrain_epochs,
    )
    model = build_model(params, num_users, num_items, device)
    model.load_pretrained(gmf_model, mlp_model, alpha=0.5)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    del gmf_model, mlp_model
    criterion = torch.nn.BCEWithLogitsLoss()
    train_rng = np.random.default_rng(seed)

    print(
        f"\n[Final training] Train + validation positive interactions: "
        f"{len(final_positives):,}"
    )
    for epoch in range(1, best_epoch + 1):
        binary_train = sample_ncf_training_frame(
            final_positives,
            seen_items_by_user,
            num_items,
            int(train_rng.integers(0, np.iinfo(np.int64).max)),
            negative_ratio=4,
        )
        train_loader = make_loader(binary_train, params["batch_size"], True, device)
        model.train()
        total_loss = 0.0
        for users, items, labels in train_loader:
            users = users.to(device)
            items = items.to(device)
            labels = labels.to(device).float()
            loss = criterion(model(users, items), labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item() * len(labels)
        print(
            f"Epoch {epoch}/{best_epoch} | Train BCE: "
            f"{total_loss / len(binary_train):.4f}"
        )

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
                key: value for key, value in params.items() if key != "mlp_dims"
            },
            "epochs": best_epoch,
            "pretrain_epochs": final_pretrain_epochs,
        },
        checkpoint_path,
    )
    return model


@torch.no_grad()
def predict_logits(model, frame, device, batch_size=8192):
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
        scores.append(model(users, items).detach().cpu().numpy())
    return np.concatenate(scores).astype(np.float64)


def fit_score_calibration(model, training_ratings, device):
    scores = predict_logits(model, training_ratings, device)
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


@torch.no_grad()
def evaluate_calibrated_ratings(model, frame, calibration, device):
    scores = predict_logits(model, frame, device)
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
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-seed", type=int, default=42)
    parser.add_argument("--positive-threshold", type=float)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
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
    parser.add_argument(
        "--validation-negatives-file",
        type=Path,
        help="Shared validation negatives sampled against train + validation.",
    )
    args = parser.parse_args()
    if (
        args.trials < 1
        or args.epochs < 1
        or args.pretrain_epochs < 1
        or args.patience < 1
    ):
        parser.error(
            "--trials, --epochs, --pretrain-epochs, and --patience must be positive."
        )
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
        positive_threshold,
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

    train_positives = train_df.loc[
        train_df["rating"] >= positive_threshold
    ].reset_index(drop=True)
    validation_positives = validation_df.loc[
        validation_df["rating"] >= positive_threshold
    ].reset_index(drop=True)
    if train_positives.empty:
        raise ValueError(
            f"No training ratings meet positive threshold {positive_threshold:g}."
        )
    validation_ranking_positives = ranking_positives(
        validation_df, positive_threshold, args.seed + 1
    )
    validation_seen_index = build_train_validation_seen_index(experiment)
    validation_negatives = get_or_create_negative_samples(
        validation_ranking_positives,
        validation_seen_index,
        args.negative_seed + 1,
        args.validation_negatives_file
        or output_dir / "validation_negatives_train_val.json",
    )
    tune_seen_items = build_seen_items_by_user(train_df, num_users)

    best_result, trial_results = tune_parameters(
        train_positives,
        validation_ranking_positives,
        validation_negatives,
        tune_seen_items,
        validation_seen_index,
        num_items,
        num_users,
        device,
        args.trials,
        args.epochs,
        args.pretrain_epochs,
        args.patience,
        args.seed,
    )
    best_params = best_result["params"]
    print(
        f"\n[Selected] Trial {best_result['trial']}: "
        f"validation NDCG@10={best_result['val_ndcg@10']:.4f}, "
        f"epoch={best_result['best_epoch']}"
    )

    checkpoint_path = output_dir / "ncf_model.pt"
    final_seen_items = build_seen_items_by_user(
        pd.concat([train_df, validation_df], ignore_index=True),
        num_users,
    )
    model = train_final_model(
        train_positives,
        validation_positives,
        final_seen_items,
        num_items,
        best_params,
        best_result["best_epoch"],
        num_users,
        device,
        args.seed,
        checkpoint_path,
        (
            best_result["gmf_pretrain_best_epoch"],
            best_result["mlp_pretrain_best_epoch"],
        ),
    )
    calibration = fit_score_calibration(
        model,
        pd.concat([train_df, validation_df], ignore_index=True),
        device,
    )
    rating_metrics = evaluate_calibrated_ratings(model, test_df, calibration, device)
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
                "gmf_pretrain_best_epoch": result["gmf_pretrain_best_epoch"],
                "mlp_pretrain_best_epoch": result["mlp_pretrain_best_epoch"],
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
                    ranking_test,
                    test_negatives,
                    validation_negatives,
                ),
                "model": "ncf",
                "selected_trial": best_result["trial"],
                "best_params": {
                    **best_params,
                    "mlp_dims": list(best_params["mlp_dims"]),
                },
                "best_epoch": best_result["best_epoch"],
                "pretrain_max_epochs": args.pretrain_epochs,
                "pretrain_best_epochs": {
                    "gmf": best_result["gmf_pretrain_best_epoch"],
                    "mlp": best_result["mlp_pretrain_best_epoch"],
                },
                "pretrain_alpha": 0.5,
                "best_validation_hr@10": best_result["val_hr@10"],
                "best_validation_ndcg@10": best_result["val_ndcg@10"],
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
