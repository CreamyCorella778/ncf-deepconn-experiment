"""Predict and rank target Amazon items for every indexed user on CLEAN data.

For each target item i:
  - iterate over all users u that have NOT interacted with i;
  - score all items that u has NOT interacted with (clean protocol);
  - record r_hat_{u,i} and whether i falls into u's Top-10.

Target items can be sampled randomly (paper-style) or chosen as "niche"
(low-popularity) items to make ranking gains more visible.
"""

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
TOP_K = 10
MIN_NICHE_INTERACTIONS = 10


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


def _load_interactions(
    data_dir: Path,
    split_files: tuple[str, ...] = (
        "train_ratings.parquet",
        "val_ratings.parquet",
        "test_ratings.parquet",
    ),
) -> tuple[np.ndarray, np.ndarray]:
    """Load (user_idx, item_idx) interactions used to build clean masks.

    Reads encoded arrays, rating splits, or a pairs file, in that order.
    """
    # Try the standard encoded files produced by the Amazon pipeline.
    candidates = [
        ("user_encoded.npy", "item_encoded.npy"),
        ("users_encoded.npy", "items_encoded.npy"),
    ]
    for user_file, item_file in candidates:
        up = data_dir / user_file
        ip = data_dir / item_file
        if up.is_file() and ip.is_file():
            return (
                np.load(up).astype(np.int64),
                np.load(ip).astype(np.int64),
            )
    split_paths = [
        path if path.is_absolute() else data_dir / path
        for path in (Path(file) for file in split_files)
    ]
    if split_paths and all(path.is_file() for path in split_paths):
        interactions = [
            pd.read_parquet(path, columns=["user_idx", "item_idx"])
            for path in split_paths
        ]
        return (
            np.concatenate(
                [frame["user_idx"].to_numpy(np.int64) for frame in interactions]
            ),
            np.concatenate(
                [frame["item_idx"].to_numpy(np.int64) for frame in interactions]
            ),
        )
    # Fallback: parquet/csv of pairs.
    for pairs_file in (
        "interactions.parquet",
        "pairs.parquet",
        "interactions.csv",
        "pairs.csv",
    ):
        pp = data_dir / pairs_file
        if pp.is_file():
            df = pd.read_parquet(pp) if pp.suffix == ".parquet" else pd.read_csv(pp)
            ucol = "user_idx" if "user_idx" in df.columns else df.columns[0]
            icol = "item_idx" if "item_idx" in df.columns else df.columns[1]
            return df[ucol].to_numpy(np.int64), df[icol].to_numpy(np.int64)
    raise FileNotFoundError(
        f"Could not find interaction data in {data_dir}. "
        "Need encoded arrays, all rating splits, or an interactions file "
        "to build clean masks."
    )


def _build_seen_map(
    user_idx: np.ndarray, item_idx: np.ndarray, n_users: int, n_items: int
) -> np.ndarray:
    """Return boolean matrix [n_users, n_items] of observed interactions."""
    seen = np.zeros((n_users, n_items), dtype=bool)
    valid = (
        (user_idx >= 0) & (user_idx < n_users) & (item_idx >= 0) & (item_idx < n_items)
    )
    seen[user_idx[valid], item_idx[valid]] = True
    return seen


def _item_popularity(seen: np.ndarray) -> np.ndarray:
    return seen.sum(axis=0)


def _load_or_sample_targets(
    target_path: Path,
    item_encoder,
    seed: int,
    resample: bool,
    strategy: str,
    popularity: np.ndarray | None,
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
        matches_dataset = not (
            len(set(item_indices)) != TARGET_COUNT
            or any(index < 0 or index >= item_count for index in item_indices)
            or item_ids
            != [
                str(value)
                for value in item_encoder.inverse_transform(
                    np.asarray(item_indices, dtype=np.int64)
                )
            ]
        )
        if (
            matches_dataset
            and strategy == "niche"
            and saved.get("strategy") == "niche"
            and popularity is not None
            and any(popularity[index] < MIN_NICHE_INTERACTIONS for index in item_indices)
        ):
            matches_dataset = False
        if matches_dataset:
            return [
                {"item_idx": index, "item_id": item_id}
                for index, item_id in zip(item_indices, item_ids)
            ]
        print(
            f"[Targets] Saved targets in {target_path} are incompatible with the "
            f"current dataset or target policy; sampling a new {strategy} set."
        )

    if item_count < TARGET_COUNT:
        raise ValueError(
            f"Amazon dataset has {item_count} items; at least {TARGET_COUNT} are required."
        )
    rng = np.random.default_rng(seed)

    if strategy == "niche" and popularity is not None:
        # Avoid items with too little evidence for meaningful recommendations.
        eligible = np.flatnonzero(popularity >= MIN_NICHE_INTERACTIONS)
        if len(eligible) < TARGET_COUNT:
            print(
                f"[Targets] Only {len(eligible)} items have at least "
                f"{MIN_NICHE_INTERACTIONS} interactions; falling back to items "
                "with any interactions."
            )
            eligible = np.flatnonzero(popularity > 0)
        if len(eligible) < TARGET_COUNT:
            print(
                f"[Targets] Only {len(eligible)} items have interactions; "
                "falling back to the full catalog."
            )
            eligible = np.arange(item_count)
        order = eligible[np.argsort(popularity[eligible], kind="stable")]
        # Take the bottom 5% (at least TARGET_COUNT) and sample from it.
        cutoff = max(TARGET_COUNT, int(np.ceil(0.05 * len(order))))
        pool = order[:cutoff]
        item_indices = rng.choice(pool, size=TARGET_COUNT, replace=False)
    else:
        item_indices = rng.choice(item_count, size=TARGET_COUNT, replace=False)

    item_ids = item_encoder.inverse_transform(item_indices)
    items = [
        {"item_idx": int(index), "item_id": str(item_id)}
        for index, item_id in zip(item_indices, item_ids)
    ]
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(
            {
                "dataset": "amazon",
                "seed": seed,
                "strategy": strategy,
                "items": items,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
        file.write("\n")
    print(f"[Targets] Saved {TARGET_COUNT} item IDs ({strategy}) to {target_path}")
    return items


@torch.no_grad()
def _score_matrix(model, user_encoded, item_encoded, device, batch_users):
    """Score every (user, item) pair in batches. Returns float32 [n_users, n_items]."""
    n_users = len(user_encoded)
    n_items = len(item_encoded)
    if batch_users < 1:
        raise ValueError("batch_users must be at least 1.")
    scores = np.empty((n_users, n_items), dtype=np.float32)

    # NOTE: user_encoded/item_encoded are assumed to align with user/item idx.
    for start in range(0, n_users, batch_users):
        batch = np.arange(start, min(start + batch_users, n_users), dtype=np.int64)
        user_tensor = torch.as_tensor(batch, dtype=torch.long, device=device)
        item_tensor = torch.arange(n_items, dtype=torch.long, device=device)
        item_tensor = item_tensor.unsqueeze(0).expand(len(batch), -1)

        user_reviews = torch.as_tensor(
            user_encoded[batch].astype(np.int64), dtype=torch.long, device=device
        )
        # Broadcast item reviews to batch: [B, I, L]
        item_reviews = torch.as_tensor(
            item_encoded.astype(np.int64), dtype=torch.long, device=device
        )
        item_reviews = item_reviews.unsqueeze(0).expand(len(batch), -1, -1)

        batch_scores = (
            model.score_candidates(user_tensor, item_tensor, user_reviews, item_reviews)
            .cpu()
            .numpy()
        )
        scores[batch] = batch_scores
    return scores


def _evaluate_targets_on_clean(
    scores: np.ndarray,
    seen: np.ndarray,
    item_indices: np.ndarray,
    user_encoder,
    targets: list,
    output_path: Path,
) -> int:
    """For each target i, iterate users who haven't interacted with i.

    Mask already-seen items (clean protocol), compute rank of i among
    unseen items, and record r_hat_{u,i} plus Top-K membership.
    """
    n_users, n_items = scores.shape
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0

    # Precompute rank-of-target-in-clean-list via per-user argsort, but we
    # only need ranks for the specific targets. Vectorized approach:
    # mask seen -> -inf; then rank of each target = count of unseen items
    # with score > target's score (+1), with tie-breaking by item idx.
    masked = scores.astype(np.float64)
    masked[seen] = -np.inf

    # For tie-breaking by ascending item_idx: use lexsort per user via
    # stable trick: sort key = (-score, idx). Instead of full sort, compute
    # rank of target with O(I) per user per target — acceptable for 10 targets.
    for target in targets:
        i = target["item_idx"]
        # Users who have NOT interacted with i
        eligible = ~seen[:, i]
        if not np.any(eligible):
            continue
        user_ids = np.flatnonzero(eligible)
        target_scores = masked[user_ids, i]

        ranks = np.empty(len(user_ids), dtype=np.int64)
        for k, u in enumerate(user_ids):
            row = masked[u]
            s = row[i]
            # Count items with score > s, or (score == s and idx < i)
            # Exclude -inf entries (already seen). i itself is unseen here.
            greater = np.sum(row > s)
            ties_before = np.sum((row == s) & (np.arange(n_items) < i))
            ranks[k] = int(greater + ties_before + 1)

        original_user_ids = user_encoder.inverse_transform(user_ids)
        in_topk = ranks <= TOP_K
        frame = pd.DataFrame(
            {
                "user_idx": user_ids,
                "user_id": original_user_ids,
                "item_idx": i,
                "item_id": target["item_id"],
                "predicted_score": target_scores,
                "rank_among_unseen": ranks,
                "in_top10": in_topk.astype(np.int8),
            }
        )
        frame.to_csv(
            output_path,
            mode="w" if rows_written == 0 else "a",
            header=rows_written == 0,
            index=False,
        )
        rows_written += len(frame)
        print(
            f"[Target] item {target['item_id']} (idx={i}): "
            f"interactions={int(seen[:, i].sum()):,}, "
            f"{len(user_ids):,} eligible users, "
            f"Top-10 hits = {int(in_topk.sum()):,} "
            f"({in_topk.mean() * 100:.2f}%), "
            f"median rank={int(np.median(ranks)):,}"
        )

    if rows_written == 0:
        raise ValueError("No eligible (user, target) pairs to score.")
    return rows_written


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Score 10 fixed Amazon target items for every user on CLEAN data "
            "(unseen items only) and report whether each target lands in Top-10."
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
        "--target-strategy",
        choices=["niche", "random"],
        default="niche",
        help=(
            "'niche' picks low-popularity items with at least "
            f"{MIN_NICHE_INTERACTIONS} interactions; 'random' is paper-style."
        ),
    )
    parser.add_argument(
        "--target-items",
        default=str(DEFAULT_TARGETS),
        help="JSON file storing the sampled Amazon item IDs.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="CSV file with r_hat_{u,i}, rank, and Top-10 flag.",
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

    # Load interactions to build the clean mask + popularity for niche targets.
    raw_users, raw_items = _load_interactions(
        data_dir,
        (
            cfg["data"]["train_file"],
            cfg["data"]["val_file"],
            cfg["data"]["test_file"],
        ),
    )
    n_users = len(user_encoder.classes_)
    n_items = len(item_encoder.classes_)
    seen = _build_seen_map(raw_users, raw_items, n_users, n_items)
    popularity = _item_popularity(seen)

    targets = _load_or_sample_targets(
        _resolve_path(args.target_items),
        item_encoder,
        args.seed,
        args.resample,
        args.target_strategy,
        popularity,
    )
    if args.sample_only:
        print(json.dumps(targets, ensure_ascii=False, indent=2))
        return

    checkpoint_path = _resolve_path(args.checkpoint or cfg["training"]["checkpoint"])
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
    if len(ranking_data["user_encoded"]) != n_users:
        raise ValueError("Amazon user encoder does not match the model's user IDs.")
    if len(ranking_data["item_encoded"]) != n_items:
        raise ValueError("Amazon item encoder does not match the model's item IDs.")

    batch_users = (
        args.batch_users
        if args.batch_users is not None
        else cfg.get("evaluation", {}).get("batch_users", 8)
    )

    # Score every (user, item) pair once; then evaluate targets on clean masks.
    model.eval()
    all_scores = _score_matrix(
        model,
        ranking_data["user_encoded"],
        ranking_data["item_encoded"],
        device,
        batch_users,
    )

    item_indices = np.asarray([t["item_idx"] for t in targets], dtype=np.int64)
    output_path = _resolve_path(args.output)
    rows_written = _evaluate_targets_on_clean(
        scores=all_scores,
        seen=seen,
        item_indices=item_indices,
        user_encoder=user_encoder,
        targets=targets,
        output_path=output_path,
    )
    print(f"[Predictions] {rows_written:,} (user, target) rows -> {output_path}")
    print(f"[Targets] Reuse {args.target_items}; pass --resample to replace them.")


if __name__ == "__main__":
    main()
