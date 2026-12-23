"""Run paired multi-seed test evaluations for NCF and DeepCoNN."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_compare import build_deepconn, build_ncf
from src.metrics import (
    build_seen_items_index,
    evaluate_rmse_mae,
    sample_test_negatives,
)
from src.preprocessing import load_ratings
from src.train import fit
from src.utils import get_device, load_config, resolve_data_dir, set_seed

ROOT = Path(__file__).resolve().parent
DEFAULT_SEEDS = (42, 100, 2024)


def _prepare_configs(config_paths):
    configs = []
    for config_path in config_paths:
        cfg = load_config(config_path)
        if cfg.get("model") not in {"ncf", "deepconn"}:
            raise ValueError(f"Unsupported model in {config_path}: {cfg.get('model')}")
        cfg["data"]["dir"] = str(resolve_data_dir(cfg["data"], ROOT))
        configs.append((Path(config_path).stem, cfg))

    if len(configs) != 2 or {cfg["model"] for _, cfg in configs} != {
        "ncf",
        "deepconn",
    }:
        raise ValueError("Provide exactly one NCF config and one DeepCoNN config.")

    _, first = configs[0]
    _, second = configs[1]
    shared_data = ("dir", "train_file", "val_file", "test_file")
    if any(first["data"].get(key) != second["data"].get(key) for key in shared_data):
        raise ValueError("NCF and DeepCoNN configs must use the same rating splits.")
    first_evaluation = first.get("evaluation", {})
    second_evaluation = second.get("evaluation", {})
    if any(
        first_evaluation.get(key, default) != second_evaluation.get(key, default)
        for key, default in (("k", 10), ("negatives_per_positive", 99))
    ):
        raise ValueError(
            "NCF and DeepCoNN configs must use the same ranking K and "
            "negatives_per_positive."
        )
    return configs


def _make_test_negatives(cfg, negative_seed):
    data = cfg["data"]
    splits = [
        load_ratings(data["dir"], data[key])
        for key in ("train_file", "val_file", "test_file")
    ]
    all_users = np.concatenate([frame["user_idx"].to_numpy() for frame in splits])
    all_items = np.concatenate([frame["item_idx"].to_numpy() for frame in splits])
    if (all_users < 0).any() or (all_items < 0).any():
        raise ValueError("Interaction IDs must be non-negative.")
    num_users = int(all_users.max()) + 1
    num_items = int(all_items.max()) + 1
    seen_index = build_seen_items_index(splits, num_users, num_items)
    test_df = splits[2]
    negatives = sample_test_negatives(
        test_df[["user_idx", "item_idx"]],
        seen_index,
        count=cfg.get("evaluation", {}).get("negatives_per_positive", 99),
        seed=negative_seed,
    )
    return test_df, negatives


@torch.no_grad()
def _save_rating_predictions(model, loader, device, model_name, seed, output_path):
    model.eval()
    sample_index = 0
    squared_error = 0.0
    absolute_error = 0.0
    count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for batch in loader:
        *inputs, ratings = batch
        inputs = [value.to(device) for value in inputs]
        ratings = ratings.to(device)
        predictions = torch.clamp(model(*inputs), 1.0, 5.0)
        users, items = inputs[:2]
        actual = ratings.cpu().numpy()
        predicted = predictions.cpu().numpy()
        rows = pd.DataFrame(
            {
                "model": model_name,
                "seed": seed,
                "sample_index": np.arange(sample_index, sample_index + len(actual)),
                "user_idx": users.cpu().numpy(),
                "item_idx": items.cpu().numpy(),
                "rating": actual,
                "predicted_rating": predicted,
            }
        )
        rows.to_csv(
            output_path,
            mode="w" if sample_index == 0 else "a",
            header=sample_index == 0,
            index=False,
        )
        error = predicted - actual
        squared_error += float(np.square(error).sum())
        absolute_error += float(np.abs(error).sum())
        count += len(actual)
        sample_index += len(actual)

    if count == 0:
        raise ValueError("Cannot evaluate an empty test split.")
    return {
        "rmse": float(np.sqrt(squared_error / count)),
        "mae": absolute_error / count,
    }


@torch.no_grad()
def _save_ranking_predictions(
    model,
    positives,
    negative_samples,
    device,
    model_name,
    seed,
    output_path,
    batch_users,
    user_encoded=None,
    item_encoded=None,
    k=10,
):
    model.eval()
    users = positives["user_idx"].to_numpy(dtype=np.int64, copy=False)
    positive_items = positives["item_idx"].to_numpy(dtype=np.int64, copy=False)
    candidate_count = len(next(iter(negative_samples.values()))) + 1
    hits = 0
    ndcg = 0.0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for start in range(0, len(users), batch_users):
        end = min(start + batch_users, len(users))
        batch_users_ids = users[start:end]
        batch_positive_items = positive_items[start:end]
        candidates = np.empty((len(batch_users_ids), candidate_count), dtype=np.int64)
        candidates[:, 0] = batch_positive_items
        candidates[:, 1:] = np.asarray(
            [negative_samples[int(user_id)] for user_id in batch_users_ids],
            dtype=np.int64,
        )

        if user_encoded is None:
            expanded_users = np.repeat(batch_users_ids, candidate_count)
            scores = model(
                torch.as_tensor(expanded_users, dtype=torch.long, device=device),
                torch.as_tensor(
                    candidates.reshape(-1), dtype=torch.long, device=device
                ),
            )
        else:
            user_tensor = torch.as_tensor(
                batch_users_ids, dtype=torch.long, device=device
            )
            item_tensor = torch.as_tensor(candidates, dtype=torch.long, device=device)
            user_reviews = torch.as_tensor(
                user_encoded[batch_users_ids].astype(np.int64),
                dtype=torch.long,
                device=device,
            )
            item_reviews = torch.as_tensor(
                item_encoded[candidates.reshape(-1)].astype(np.int64),
                dtype=torch.long,
                device=device,
            ).reshape(len(batch_users_ids), candidate_count, -1)
            scores = model.score_candidates(
                user_tensor, item_tensor, user_reviews, item_reviews
            )

        scores = scores.reshape(len(batch_users_ids), candidate_count)
        score_array = scores.cpu().numpy()
        ranks = 1 + np.sum(
            (score_array[:, 1:] > score_array[:, :1])
            | (
                (score_array[:, 1:] == score_array[:, :1])
                & (candidates[:, 1:] < batch_positive_items[:, None])
            ),
            axis=1,
        )
        hits += int(np.sum(ranks <= k))
        ndcg += float(np.sum(np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)))

        records = []
        for row, rank in enumerate(ranks):
            candidate_ranks = 1 + np.sum(
                (score_array[row, None, :] > score_array[row, :, None])
                | (
                    (score_array[row, None, :] == score_array[row, :, None])
                    & (candidates[row, None, :] < candidates[row, :, None])
                ),
                axis=1,
            )
            for position, item_id in enumerate(candidates[row]):
                records.append(
                    {
                        "model": model_name,
                        "seed": seed,
                        "sample_index": start + row,
                        "user_idx": int(batch_users_ids[row]),
                        "positive_item_idx": int(batch_positive_items[row]),
                        "candidate_item_idx": int(item_id),
                        "is_positive": position == 0,
                        "predicted_score": float(score_array[row, position]),
                        "candidate_rank": int(candidate_ranks[position]),
                        "positive_rank": int(rank),
                    }
                )
        pd.DataFrame(records).to_csv(
            output_path,
            mode="w" if start == 0 else "a",
            header=start == 0,
            index=False,
        )

    if len(users) == 0:
        raise ValueError("Cannot evaluate an empty test split.")
    return {
        f"hr@{k}": hits / len(users),
        f"ndcg@{k}": ndcg / len(users),
    }


def _run_one(cfg_name, base_cfg, seed, negative_seed, negative_samples, output_dir):
    cfg = copy.deepcopy(base_cfg)
    cfg["seed"] = seed
    set_seed(seed)
    device = get_device(cfg["training"].get("device", "auto"))
    build_fn = build_ncf if cfg["model"] == "ncf" else build_deepconn
    model, train_loader, val_loader, test_loader, ranking_data = build_fn(cfg, device)

    run_dir = output_dir / cfg["model"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "best_model.pt"
    training = cfg["training"]
    model, _ = fit(
        model,
        train_loader,
        val_loader,
        torch.optim.Adam(
            model.parameters(),
            lr=training["lr"],
            weight_decay=training["weight_decay"],
        ),
        torch.nn.MSELoss(),
        device,
        evaluate_rmse_mae,
        epochs=training["epochs"],
        patience=training["patience"],
        ckpt_path=str(checkpoint),
    )

    rating_metrics = _save_rating_predictions(
        model,
        test_loader,
        device,
        cfg["model"],
        seed,
        run_dir / "rating_predictions.csv",
    )
    evaluation = cfg.get("evaluation", {})
    ranking_metrics = _save_ranking_predictions(
        model,
        ranking_data["positives"],
        negative_samples,
        device,
        cfg["model"],
        seed,
        run_dir / "ranking_candidates.csv",
        batch_users=evaluation.get(
            "batch_users", 8 if cfg["model"] == "deepconn" else 256
        ),
        user_encoded=ranking_data.get("user_encoded"),
        item_encoded=ranking_data.get("item_encoded"),
        k=evaluation.get("k", 10),
    )
    metrics = {
        "model": cfg["model"],
        "config": cfg_name,
        "seed": seed,
        "negative_seed": negative_seed,
        **rating_metrics,
        **ranking_metrics,
    }
    print(f"[{cfg['model']} seed={seed}] {metrics}")
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Paired multi-seed evaluation of NCF and DeepCoNN."
    )
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="Pass one NCF config and one DeepCoNN config.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help="Training seeds (default: 42 100 2024 2025 2026).",
    )
    parser.add_argument(
        "--negative-seed",
        type=int,
        default=42,
        help="One fixed seed used to sample ranking negatives for every run.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "multi_seed",
        help="Directory for prediction files and metric summaries.",
    )
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain at least two unique integers.")

    configs = _prepare_configs(args.config)
    test_df, negative_samples = _make_test_negatives(configs[0][1], args.negative_seed)
    if test_df.empty:
        raise ValueError("The configured test split is empty.")
    for _, cfg in configs[1:]:
        other_test = load_ratings(cfg["data"]["dir"], cfg["data"]["test_file"])
        if not test_df.equals(other_test):
            raise ValueError("NCF and DeepCoNN test split contents do not match.")

    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    negative_path = output_dir / "fixed_test_negatives.json"
    with negative_path.open("w", encoding="utf-8") as file:
        json.dump(negative_samples, file, sort_keys=True)

    all_metrics = []
    for seed in args.seeds:
        for cfg_name, cfg in configs:
            all_metrics.append(
                _run_one(
                    cfg_name,
                    cfg,
                    seed,
                    args.negative_seed,
                    negative_samples,
                    output_dir,
                )
            )

    metrics_frame = pd.DataFrame(all_metrics)
    metrics_frame.to_csv(output_dir / "metrics_by_seed.csv", index=False)
    metric_names = [
        column
        for column in metrics_frame.columns
        if column in {"rmse", "mae"} or column.startswith(("hr@", "ndcg@"))
    ]
    summary_rows = []
    for model_name, model_metrics in metrics_frame.groupby("model", sort=False):
        for metric in metric_names:
            values = model_metrics[metric].to_numpy(dtype=np.float64)
            summary_rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "n_seeds": len(values),
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(
        "\nMean and sample standard deviation across seeds:\n"
        f"{summary.to_string(index=False)}"
    )
    print(f"Saved paired negatives and results under: {output_dir}")


if __name__ == "__main__":
    main()
