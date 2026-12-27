"""Shared dataset loading, splits, and evaluation for the three baselines."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import (
    build_seen_items_index,
    evaluate_sampled_ranking,
    sample_test_negatives,
)
from src.preprocessing import load_ratings

RANKING_K = 10
NEGATIVES_PER_POSITIVE = 100
DATASETS = ("movielens", "amazon", "yelp")
TRAINING_PROTOCOL_VERSION = "implicit-ranking-v2"


def normalize_dataset_name(name):
    normalized = name.casefold().replace("-", "_")
    if normalized == "amazon_books":
        normalized = "amazon"
    if normalized not in DATASETS:
        raise ValueError(
            f"Unsupported dataset {name!r}; choose movielens, amazon_books, or yelp."
        )
    return normalized


def load_movielens(ratings_path):
    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        engine="python",
        names=("user_id", "item_id", "rating", "timestamp"),
        dtype={
            "user_id": np.int64,
            "item_id": np.int64,
            "rating": np.float32,
            "timestamp": np.int64,
        },
    )
    if ratings.empty:
        raise ValueError(f"No ratings found in {ratings_path}.")
    if not ratings["rating"].between(1.0, 5.0).all():
        raise ValueError("MovieLens ratings must be between 1 and 5.")
    if ratings.duplicated(["user_id", "item_id"]).any():
        raise ValueError("MovieLens data contains duplicate user-item ratings.")

    user_ids = sorted(ratings["user_id"].unique().tolist())
    item_ids = sorted(ratings["item_id"].unique().tolist())
    user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
    item_to_idx = {item_id: idx for idx, item_id in enumerate(item_ids)}
    ratings["user_idx"] = ratings["user_id"].map(user_to_idx).astype(np.int64)
    ratings["item_idx"] = ratings["item_id"].map(item_to_idx).astype(np.int64)
    return ratings[["user_idx", "item_idx", "rating"]], user_to_idx, item_to_idx


def split_by_user(ratings, seed, validation_fraction=0.1, test_fraction=0.1):
    """Make deterministic per-user splits, keeping every user in the train set."""
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("Validation and test fractions must be positive.")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must sum to less than 1.")

    rng = np.random.default_rng(seed)
    train_rows, validation_rows, test_rows = [], [], []
    for _, group in ratings.groupby("user_idx", sort=True):
        rows = group.index.to_numpy()
        if len(rows) < 3:
            raise ValueError("Each user must have at least three ratings to split.")
        rows = rng.permutation(rows)
        test_count = max(1, int(round(len(rows) * test_fraction)))
        validation_count = max(1, int(round(len(rows) * validation_fraction)))
        if test_count + validation_count >= len(rows):
            raise ValueError("Split fractions leave no training ratings for a user.")
        test_rows.extend(rows[:test_count])
        validation_rows.extend(rows[test_count : test_count + validation_count])
        train_rows.extend(rows[test_count + validation_count :])

    columns = ["user_idx", "item_idx", "rating"]
    return tuple(
        ratings.loc[indices, columns].reset_index(drop=True)
        for indices in (train_rows, validation_rows, test_rows)
    )


def _resolve_path(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def load_dataset_splits(dataset, data_dir=None, ratings_file="ratings.dat", seed=42):
    dataset = normalize_dataset_name(dataset)
    if data_dir is None:
        data_dir = (
            SCRIPT_DIR / "ml-1m"
            if dataset == "movielens"
            else ROOT / "data" / "processed" / dataset
        )
    data_dir = _resolve_path(data_dir)

    user_to_idx = None
    item_to_idx = None
    if dataset == "movielens":
        ratings_path = Path(ratings_file)
        if not ratings_path.is_absolute():
            ratings_path = data_dir / ratings_path
        ratings, user_to_idx, item_to_idx = load_movielens(ratings_path)
        train, validation, test = split_by_user(ratings, seed)
    else:
        train = load_ratings(data_dir, "train_ratings.parquet")
        validation = load_ratings(data_dir, "val_ratings.parquet")
        test = load_ratings(data_dir, "test_ratings.parquet")
        ratings_path = data_dir

    frames = [train, validation, test]
    required = {"user_idx", "item_idx", "rating"}
    for name, frame in zip(("train", "validation", "test"), frames):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} split is missing columns: {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{name} split is empty in {data_dir}.")
        frame["user_idx"] = frame["user_idx"].astype(np.int64)
        frame["item_idx"] = frame["item_idx"].astype(np.int64)
        frame["rating"] = frame["rating"].astype(np.float32)
        if frame[["user_idx", "item_idx", "rating"]].isna().any().any():
            raise ValueError(f"{name} split contains null user/item/rating values.")
        if (
            (frame["user_idx"] < 0).any()
            or (frame["item_idx"] < 0).any()
            or not frame["rating"].between(1.0, 5.0).all()
        ):
            raise ValueError(f"{name} split contains invalid IDs or ratings.")

    all_ratings = pd.concat(frames, ignore_index=True)
    if all_ratings.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError("Rating splits contain duplicate user-item interactions.")
    num_users = int(all_ratings["user_idx"].max()) + 1
    num_items = int(all_ratings["item_idx"].max()) + 1
    if dataset == "movielens" and (
        num_users != len(user_to_idx) or num_items != len(item_to_idx)
    ):
        raise ValueError("MovieLens ID maps do not match its split indices.")

    split_signature = hash_splits(frames)
    return {
        "dataset": dataset,
        "data_dir": data_dir,
        "ratings_path": ratings_path,
        "seed": seed,
        "train": train,
        "validation": validation,
        "test": test,
        "num_users": num_users,
        "num_items": num_items,
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "split_signature": split_signature,
    }


def hash_splits(frames):
    digest = hashlib.sha256()
    for split_name, frame in zip(("train", "validation", "test"), frames):
        digest.update(split_name.encode("ascii"))
        ordered = frame[["user_idx", "item_idx", "rating"]].sort_values(
            ["user_idx", "item_idx"], kind="mergesort"
        )
        digest.update(
            ordered["user_idx"].to_numpy(dtype=np.int64, copy=True).tobytes()
        )
        digest.update(
            ordered["item_idx"].to_numpy(dtype=np.int64, copy=True).tobytes()
        )
        digest.update(
            ordered["rating"].to_numpy(dtype=np.float32, copy=True).tobytes()
        )
    return digest.hexdigest()


def ranking_positives(frame, positive_threshold, seed):
    eligible = frame.loc[frame["rating"] >= positive_threshold]
    if eligible.empty:
        raise ValueError(
            f"No held-out ratings >= {positive_threshold:g} for ranking evaluation."
        )
    rng = np.random.default_rng(seed)
    chosen_rows = [
        rng.choice(group.index.to_numpy())
        for _, group in eligible.groupby("user_idx", sort=True)
    ]
    return (
        eligible.loc[chosen_rows, ["user_idx", "item_idx"]]
        .sort_values("user_idx", kind="mergesort")
        .reset_index(drop=True)
    )


def validate_negative_samples(negatives, positives, seen_index):
    users = np.unique(positives["user_idx"].to_numpy(dtype=np.int64, copy=False))
    if set(map(int, negatives)) != set(map(int, users)):
        raise ValueError("Negative samples must contain exactly the ranking users.")
    for user in users:
        items = np.asarray(negatives[int(user)], dtype=np.int64)
        if (
            items.shape != (NEGATIVES_PER_POSITIVE,)
            or np.any(items < 0)
            or np.any(items >= seen_index.num_items)
            or len(np.unique(items)) != NEGATIVES_PER_POSITIVE
            or np.isin(items, seen_index.for_user(int(user))).any()
        ):
            raise ValueError(
                f"Invalid 100-item unseen negative sample for user {int(user)}."
            )


def get_or_create_negative_samples(
    positives, seen_index, seed, path=None
):
    expected = sample_test_negatives(
        positives,
        seen_index,
        count=NEGATIVES_PER_POSITIVE,
        seed=seed,
    )
    negatives = expected
    if path is not None:
        path = Path(path)
        if path.is_file():
            with path.open("r", encoding="utf-8") as file:
                raw = json.load(file)
            negatives = {int(user): items for user, items in raw.items()}
            if negatives != expected:
                raise ValueError(
                    f"Negative samples in {path} do not match seed {seed} "
                    "and the current split."
                )
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as file:
                json.dump(negatives, file, sort_keys=True)

    validate_negative_samples(negatives, positives, seen_index)
    return negatives


def hash_negative_samples(negatives):
    serialized = json.dumps(
        {str(user): negatives[user] for user in sorted(negatives)},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def prepare_ranking_evaluation(
    experiment,
    positive_threshold,
    negative_seed,
    negatives_file=None,
):
    frames = [
        experiment["train"],
        experiment["validation"],
        experiment["test"],
    ]
    seen_index = build_seen_items_index(
        frames, experiment["num_users"], experiment["num_items"]
    )
    positives = ranking_positives(
        experiment["test"], positive_threshold, experiment["seed"] + 1
    )
    negatives = get_or_create_negative_samples(
        positives, seen_index, negative_seed, negatives_file
    )
    return seen_index, positives, negatives


def build_train_validation_seen_index(experiment):
    return build_seen_items_index(
        [experiment["train"], experiment["validation"]],
        experiment["num_users"],
        experiment["num_items"],
    )


def evaluate_ranking(model, positives, negatives, seen_index, device):
    return evaluate_sampled_ranking(
        model,
        positives,
        seen_index,
        device,
        negative_samples=negatives,
        k=RANKING_K,
        negatives_per_positive=NEGATIVES_PER_POSITIVE,
        batch_users=256,
    )


@torch.no_grad()
def evaluate_ratings(model, frame, device, batch_size=8192):
    if frame.empty:
        raise ValueError("Cannot calculate rating metrics on an empty split.")
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    count = 0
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
        actual = torch.as_tensor(
            batch["rating"].to_numpy(dtype=np.float32, copy=True),
            dtype=torch.float32,
            device=device,
        )
        predicted = torch.clamp(model(users, items), 1.0, 5.0)
        error = predicted - actual
        squared_error += float(torch.sum(error.square()).item())
        absolute_error += float(torch.sum(error.abs()).item())
        count += len(batch)
    return {
        "rmse": float(np.sqrt(squared_error / count)),
        "mae": absolute_error / count,
    }


def evaluation_metadata(
    experiment,
    positive_threshold,
    negative_seed,
    positives,
    negatives,
    validation_negatives,
):
    return {
        "training_protocol": TRAINING_PROTOCOL_VERSION,
        "dataset": experiment["dataset"],
        "data_dir": str(experiment["data_dir"]),
        "seed": experiment["seed"],
        "split_signature": experiment["split_signature"],
        "num_users": experiment["num_users"],
        "num_items": experiment["num_items"],
        "split_sizes": {
            "train": len(experiment["train"]),
            "validation": len(experiment["validation"]),
            "test": len(experiment["test"]),
        },
        "positive_threshold": positive_threshold,
        "test_positive_count": len(positives),
        "test_positive_users": int(positives["user_idx"].nunique()),
        "test_positives_signature": hash_frame(positives),
        "ranking_k": RANKING_K,
        "negatives_per_positive": NEGATIVES_PER_POSITIVE,
        "negative_seed": negative_seed,
        "negative_samples_signature": hash_negative_samples(negatives),
        "validation_negative_samples_signature": hash_negative_samples(
            validation_negatives
        ),
    }


def hash_frame(frame):
    digest = hashlib.sha256()
    ordered = frame.sort_values(list(frame.columns), kind="mergesort")
    digest.update(pd.util.hash_pandas_object(ordered, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def save_id_mappings(experiment, output_dir):
    if experiment["user_to_idx"] is None:
        return
    with (Path(output_dir) / "id_mappings.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "user_id_to_idx": experiment["user_to_idx"],
                "item_id_to_idx": experiment["item_to_idx"],
            },
            file,
        )
