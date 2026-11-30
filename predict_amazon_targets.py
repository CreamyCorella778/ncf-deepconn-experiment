"""Predict and rank ten sampled Amazon items for every indexed user."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_compare import build_deepconn
from src.utils import get_device, load_config, resolve_data_dir


ROOT = Path(__file__).resolve().parent
DEFAULT_TARGETS = ROOT / "results" / "amazon_target_items.json"
DEFAULT_OUTPUT = ROOT / "results" / "amazon_target_predictions.csv"
TARGET_COUNT = 10


def _resolve_path(path: str) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = ROOT / resolved
    return resolved.resolve()


def _load_encoders(data_dir: Path) -> tuple:
    encoder_path = data_dir / "encoders.pkl"
    if not encoder_path.is_file():
        raise FileNotFoundError(f"Amazon ID encoders not found: {encoder_path}")
    with encoder_path.open("rb") as file:
        encoders = pickle.load(file)
    try:
        return encoders["user"], encoders["item"]
    except (TypeError, KeyError) as error:
        raise ValueError(f"Invalid Amazon ID encoders in {encoder_path}") from error


def _load_or_sample_targets(
    target_path: Path, item_encoder, seed: int, resample: bool
) -> list:
    item_count = len(item_encoder.classes_)
    if target_path.is_file() and not resample:
        with target_path.open("r", encoding="utf-8") as file:
            saved = json.load(file)
        if (
            not isinstance(saved, dict)
            or saved.get("dataset") != "amazon"
            or not isinstance(saved.get("items"), list)
        ):
            raise ValueError(f"Invalid target-item file: {target_path}")
        items = saved["items"]
        if len(items) != TARGET_COUNT:
            raise ValueError(
                f"{target_path} must contain exactly {TARGET_COUNT} target items."
            )
        try:
            item_indices = [int(item["item_idx"]) for item in items]
            item_ids = [str(item["item_id"]) for item in items]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid target items in {target_path}") from error
        if (
            len(set(item_indices)) != TARGET_COUNT
            or any(index < 0 or index >= item_count for index in item_indices)
            or item_ids
            != [
                str(value)
                for value in item_encoder.inverse_transform(
                    np.asarray(item_indices, dtype=np.int64)
                )
            ]
        ):
            raise ValueError(
                f"Target item IDs in {target_path} do not match this Amazon dataset."
            )
        return [
            {"item_idx": index, "item_id": item_id}
            for index, item_id in zip(item_indices, item_ids)
        ]

    if item_count < TARGET_COUNT:
        raise ValueError(
            f"Amazon dataset has {item_count} items; at least {TARGET_COUNT} are required."
        )
    rng = np.random.default_rng(seed)
    item_indices = rng.choice(item_count, size=TARGET_COUNT, replace=False)
    item_ids = item_encoder.inverse_transform(item_indices)
    items = [
        {"item_idx": int(index), "item_id": str(item_id)}
        for index, item_id in zip(item_indices, item_ids)
    ]
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(
            {"dataset": "amazon", "seed": seed, "items": items},
            file,
            ensure_ascii=False,
            indent=2,
        )
        file.write("\n")
    print(f"[Targets] Saved {TARGET_COUNT} item IDs to {target_path}")
    return items


def _rank_target_scores(scores: np.ndarray, item_indices: np.ndarray) -> np.ndarray:
    """Rank target items per user; ties break by ascending encoded item ID."""
    if scores.ndim != 2 or scores.shape[1] != len(item_indices):
        raise ValueError("Scores must have one column for each target item.")
    ranks = np.empty(scores.shape, dtype=np.int64)
    for row_index, row in enumerate(scores):
        order = np.lexsort((item_indices, -row))
        ranks[row_index, order] = np.arange(1, len(item_indices) + 1)
    return ranks


@torch.no_grad()
def _write_predictions(
    model,
    user_encoded: np.ndarray,
    item_encoded: np.ndarray,
    user_encoder,
    targets: list,
    device: torch.device,
    batch_users: int,
    output_path: Path,
) -> int:
    if batch_users < 1:
        raise ValueError("batch_users must be at least 1.")

    user_indices = np.arange(len(user_encoded), dtype=np.int64)
    item_indices = np.asarray([target["item_idx"] for target in targets], dtype=np.int64)
    if np.any(item_indices < 0) or np.any(item_indices >= len(item_encoded)):
        raise ValueError("A target item ID is outside the model's item range.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0

    model.eval()
    for start in range(0, len(user_indices), batch_users):
        batch_ids = user_indices[start : start + batch_users]
        candidate_indices = np.broadcast_to(
            item_indices, (len(batch_ids), len(item_indices))
        )
        user_tensor = torch.as_tensor(batch_ids, dtype=torch.long, device=device)
        item_tensor = torch.as_tensor(
            candidate_indices, dtype=torch.long, device=device
        )
        user_reviews = torch.as_tensor(
            user_encoded[batch_ids].astype(np.int64),
            dtype=torch.long,
            device=device,
        )
        item_reviews = torch.as_tensor(
            item_encoded[item_indices].astype(np.int64),
            dtype=torch.long,
            device=device,
        )
        item_reviews = item_reviews.unsqueeze(0).expand(
            len(batch_ids), -1, -1
        )
        scores = model.score_candidates(
            user_tensor, item_tensor, user_reviews, item_reviews
        ).cpu().numpy()
        ranks = _rank_target_scores(scores, item_indices)
        original_user_ids = user_encoder.inverse_transform(batch_ids)

        frame = pd.DataFrame(
            {
                "user_idx": np.repeat(batch_ids, len(item_indices)),
                "user_id": np.repeat(original_user_ids, len(item_indices)),
                "item_idx": np.tile(item_indices, len(batch_ids)),
                "item_id": np.tile(
                    [target["item_id"] for target in targets], len(batch_ids)
                ),
                "predicted_score": scores.reshape(-1),
                "rank_among_targets": ranks.reshape(-1),
            }
        )
        frame.to_csv(
            output_path,
            mode="w" if rows_written == 0 else "a",
            header=rows_written == 0,
            index=False,
        )
        rows_written += len(frame)

    if rows_written == 0:
        raise ValueError("Amazon dataset contains no users to score.")
    return rows_written


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Score ten fixed Amazon target items for every indexed user and rank "
            "the ten items separately for each user."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/deepconn_amazon.yaml",
        help="DeepCoNN Amazon YAML configuration.",
    )
    parser.add_argument(
        "--checkpoint",
        help="Model state_dict; defaults to training.checkpoint from the config.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed used only when sampling targets."
    )
    parser.add_argument(
        "--target-items",
        default=str(DEFAULT_TARGETS),
        help="JSON file storing the sampled Amazon item IDs.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="CSV file for every user/target score and per-user rank.",
    )
    parser.add_argument(
        "--batch-users",
        type=int,
        help="Users scored per batch; defaults to evaluation.batch_users or 8.",
    )
    parser.add_argument(
        "--resample",
        action="store_true",
        help="Replace the saved target IDs with a new sample using --seed.",
    )
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="Save or display the target IDs without loading a model checkpoint.",
    )
    args = parser.parse_args()

    cfg = load_config(str(_resolve_path(args.config)))
    if cfg.get("model") != "deepconn" or cfg.get("data", {}).get("dataset") != "amazon":
        raise ValueError("This predictor requires a DeepCoNN Amazon configuration.")
    data_dir = resolve_data_dir(cfg["data"], ROOT)
    cfg["data"]["dir"] = str(data_dir)
    user_encoder, item_encoder = _load_encoders(data_dir)
    targets = _load_or_sample_targets(
        _resolve_path(args.target_items), item_encoder, args.seed, args.resample
    )
    if args.sample_only:
        print(json.dumps(targets, ensure_ascii=False, indent=2))
        return

    checkpoint_path = _resolve_path(
        args.checkpoint or cfg["training"]["checkpoint"]
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"DeepCoNN checkpoint not found: {checkpoint_path}. "
            "Train the model first or pass --checkpoint."
        )

    device = get_device(cfg["training"].get("device", "auto"))
    model, _, _, _, ranking_data = build_deepconn(cfg, device)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    if len(ranking_data["user_encoded"]) != len(user_encoder.classes_):
        raise ValueError("Amazon user encoder does not match the model's user IDs.")
    output_path = _resolve_path(args.output)
    batch_users = (
        args.batch_users
        if args.batch_users is not None
        else cfg.get("evaluation", {}).get("batch_users", 8)
    )
    rows_written = _write_predictions(
        model=model,
        user_encoded=ranking_data["user_encoded"],
        item_encoded=ranking_data["item_encoded"],
        user_encoder=user_encoder,
        targets=targets,
        device=device,
        batch_users=batch_users,
        output_path=output_path,
    )
    print(
        f"[Predictions] {len(ranking_data['user_encoded']):,} users x "
        f"{len(targets)} items = {rows_written:,} rows -> {output_path}"
    )
    print(f"[Targets] Reuse {args.target_items}; pass --resample to replace them.")


if __name__ == "__main__":
    main()
