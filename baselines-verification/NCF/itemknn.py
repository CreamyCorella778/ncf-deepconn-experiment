"""Tune and train ItemKNN on MovieLens, Amazon Books, or Yelp."""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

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


class ItemKNN:
    def __init__(self, num_users, num_items):
        self.num_users = num_users
        self.num_items = num_items
        self.global_mean = 0.0
        self.user_means = None
        self.ratings_matrix = None
        self.positive_interactions = None
        self.similarity_rows = None
        self.similarity_cols = None
        self.raw_similarities = None
        self.common_counts = None
        self.similarities = None

    def fit(self, ratings, positive_threshold=4.0):
        users = ratings["user_idx"].to_numpy(dtype=np.int64, copy=False)
        items = ratings["item_idx"].to_numpy(dtype=np.int64, copy=False)
        values = ratings["rating"].to_numpy(dtype=np.float32, copy=False)
        self.global_mean = float(values.mean())
        rating_sums = np.bincount(
            users, weights=values, minlength=self.num_users
        )
        rating_counts = np.bincount(users, minlength=self.num_users)
        self.user_means = np.divide(
            rating_sums,
            rating_counts,
            out=np.full(self.num_users, self.global_mean, dtype=np.float64),
            where=rating_counts > 0,
        ).astype(np.float32)

        self.ratings_matrix = csr_matrix(
            (values, (users, items)), shape=(self.num_users, self.num_items)
        )
        positive_mask = values >= positive_threshold
        if not positive_mask.any():
            raise ValueError(
                f"No item interactions meet positive threshold "
                f"{positive_threshold:g}."
            )
        positive_users = users[positive_mask]
        positive_items = items[positive_mask]
        binary = csr_matrix(
            (
                np.ones(len(positive_users), dtype=np.float32),
                (positive_users, positive_items),
            ),
            shape=(self.num_users, self.num_items),
        )
        self.positive_interactions = binary
        dot_products = (binary.T @ binary).tocoo()
        item_norms = np.sqrt(
            np.asarray(binary.power(2).sum(axis=0)).reshape(-1)
        )
        self.similarity_rows = dot_products.row.astype(np.int64, copy=False)
        self.similarity_cols = dot_products.col.astype(np.int64, copy=False)
        self.common_counts = (binary.T @ binary).tocsr()
        edge_counts = np.asarray(
            self.common_counts[self.similarity_rows, self.similarity_cols]
        ).reshape(-1)
        norm_products = (
            item_norms[self.similarity_rows] * item_norms[self.similarity_cols]
        )
        self.raw_similarities = np.divide(
            dot_products.data,
            norm_products,
            out=np.zeros_like(dot_products.data, dtype=np.float32),
            where=norm_products > 0,
        )
        self.edge_common_counts = edge_counts
        return self

    def _build_similarity(self, neighbors, shrinkage, min_common):
        shrinkage_factors = np.divide(
            self.edge_common_counts,
            self.edge_common_counts + shrinkage,
            out=np.zeros_like(self.raw_similarities, dtype=np.float32),
            where=self.edge_common_counts + shrinkage > 0,
        )
        values = self.raw_similarities * shrinkage_factors
        valid = (
            (self.edge_common_counts >= min_common)
            & (self.similarity_rows != self.similarity_cols)
            & (values > 0.0)
        )
        rows = self.similarity_rows[valid]
        cols = self.similarity_cols[valid]
        values = values[valid]
        order = np.argsort(rows, kind="stable")
        row_counts = np.bincount(rows, minlength=self.num_items)
        offsets = np.empty(self.num_items + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(row_counts, out=offsets[1:])
        output_indices = []
        output_values = []
        output_indptr = np.zeros(self.num_items + 1, dtype=np.int64)
        for item_idx in range(self.num_items):
            start, end = offsets[item_idx : item_idx + 2]
            row_edges = order[start:end]
            if len(row_edges) > neighbors:
                row_edges = row_edges[
                    np.argpartition(values[row_edges], -neighbors)[-neighbors:]
                ]
            row_order = np.argsort(cols[row_edges], kind="stable")
            output_indices.extend(cols[row_edges][row_order])
            output_values.extend(values[row_edges][row_order])
            output_indptr[item_idx + 1] = len(output_indices)
        return csr_matrix(
            (
                np.asarray(output_values, dtype=np.float32),
                np.asarray(output_indices, dtype=np.int32),
                output_indptr,
            ),
            shape=(self.num_items, self.num_items),
        )

    def predict(self, queries, neighbors, shrinkage, min_common):
        self.similarities = self._build_similarity(
            neighbors, shrinkage, min_common
        )
        users = queries["user_idx"].to_numpy(dtype=np.int64, copy=False)
        items = queries["item_idx"].to_numpy(dtype=np.int64, copy=False)
        return self._predict_pairs(users, items)

    def _predict_pairs(self, users, items):
        if self.similarities is None:
            raise RuntimeError("Configure ItemKNN before predicting.")
        predictions = np.full(len(users), self.global_mean, dtype=np.float32)

        for user_idx in np.unique(users):
            query_rows = np.flatnonzero(users == user_idx)
            rated = self.ratings_matrix.getrow(int(user_idx))
            rated_items = rated.indices
            if not len(rated_items):
                continue
            centered_ratings = rated.data - self.user_means[user_idx]
            weights = self.similarities[items[query_rows], :][
                :, rated_items
            ].toarray()
            denominators = np.abs(weights).sum(axis=1)
            numerators = weights @ centered_ratings
            estimates = np.divide(
                numerators,
                denominators,
                out=np.zeros_like(numerators),
                where=denominators > 0,
            )
            estimates += self.user_means[user_idx]
            predictions[query_rows] = np.where(
                denominators > 0, estimates, self.user_means[user_idx]
            )

        return np.clip(predictions, 1.0, 5.0)

    def _ranking_scores(self, users, items):
        if self.similarities is None or self.positive_interactions is None:
            raise RuntimeError("Configure ItemKNN before ranking.")
        scores = np.zeros(len(users), dtype=np.float32)
        for user_idx in np.unique(users):
            query_rows = np.flatnonzero(users == user_idx)
            positive_items = self.positive_interactions.getrow(
                int(user_idx)
            ).indices
            if not len(positive_items):
                continue
            weights = self.similarities[items[query_rows], :][
                :, positive_items
            ].toarray()
            scores[query_rows] = weights.sum(axis=1)
        return scores

    def __call__(self, users, items):
        user_ids = users.detach().cpu().numpy().astype(np.int64, copy=False)
        item_ids = items.detach().cpu().numpy().astype(np.int64, copy=False)
        scores = self._ranking_scores(user_ids, item_ids)
        return torch.as_tensor(scores, dtype=torch.float32, device=users.device)

    def eval(self):
        return self

    def save(self, path, neighbors, shrinkage, min_common):
        similarities = self._build_similarity(
            neighbors, shrinkage, min_common
        )
        np.savez_compressed(
            path,
            similarity_data=similarities.data,
            similarity_indices=similarities.indices,
            similarity_indptr=similarities.indptr,
            user_means=self.user_means,
            global_mean=np.float32(self.global_mean),
            ratings_data=self.ratings_matrix.data,
            ratings_indices=self.ratings_matrix.indices,
            ratings_indptr=self.ratings_matrix.indptr,
            num_users=np.int64(self.num_users),
            num_items=np.int64(self.num_items),
            neighbors=np.int64(neighbors),
            shrinkage=np.float32(shrinkage),
            min_common=np.int64(min_common),
        )


def rating_metrics(model, queries, params):
    predictions = model.predict(
        queries,
        params["neighbors"],
        params["shrinkage"],
        params["min_common"],
    )
    actual = queries["rating"].to_numpy(dtype=np.float32, copy=False)
    errors = predictions - actual
    return {
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mae": float(np.mean(np.abs(errors))),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Tune and train ItemKNN on MovieLens, Amazon Books, or Yelp."
    )
    parser.add_argument(
        "--dataset",
        choices=("movielens", "amazon", "amazon-books", "amazon_books", "yelp"),
        default="movielens",
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ratings-file", default="ratings.dat")
    parser.add_argument("--trials", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-seed", type=int, default=42)
    parser.add_argument("--positive-threshold", type=float)
    parser.add_argument(
        "--output-dir", type=Path, help="Defaults to results/<dataset>/itemknn."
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
    if args.trials < 1:
        parser.error("--trials must be positive.")
    if args.positive_threshold is not None and not (
        1.0 <= args.positive_threshold <= 5.0
    ):
        parser.error("--positive-threshold must be in [1, 5].")

    experiment = load_dataset_splits(
        args.dataset, args.data_dir, args.ratings_file, args.seed
    )
    positive_threshold = (
        args.positive_threshold
        if args.positive_threshold is not None
        else default_positive_threshold(experiment["dataset"])
    )
    output_dir = args.output_dir or (
        SCRIPT_DIR / "results" / experiment["dataset"] / "itemknn"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df = experiment["train"]
    validation_df = experiment["validation"]
    test_df = experiment["test"]
    num_users, num_items = experiment["num_users"], experiment["num_items"]
    negatives_file = args.test_negatives_file or output_dir / "test_negatives.json"
    seen_index, ranking_test, test_negatives = prepare_ranking_evaluation(
        experiment,
        positive_threshold,
        args.negative_seed,
        negatives_file,
    )
    model = ItemKNN(num_users, num_items).fit(
        train_df, positive_threshold=positive_threshold
    )
    validation_seen_index = build_train_validation_seen_index(experiment)
    validation_positives = ranking_positives(
        validation_df, positive_threshold, args.seed + 1
    )
    validation_negatives = get_or_create_negative_samples(
        validation_positives,
        validation_seen_index,
        args.negative_seed + 1,
        args.validation_negatives_file
        or output_dir / "validation_negatives_train_val.json",
    )

    grid = list(
        itertools.product(
            (20, 50, 100),
            (0.0, 10.0, 50.0),
            (1, 5),
        )
    )
    if args.trials > len(grid):
        parser.error(f"--trials cannot exceed {len(grid)} unique configurations.")
    rng = np.random.default_rng(args.seed)
    chosen = rng.permutation(len(grid))[: args.trials]
    trial_results = []
    best_result = None
    for trial, config_idx in enumerate(chosen, start=1):
        neighbors, shrinkage, min_common = grid[int(config_idx)]
        params = {
            "neighbors": neighbors,
            "shrinkage": shrinkage,
            "min_common": min_common,
        }
        metrics = rating_metrics(model, validation_df, params)
        ranking_validation_metrics = evaluate_ranking(
            model,
            validation_positives,
            validation_negatives,
            validation_seen_index,
            torch.device("cpu"),
        )
        result = {
            "trial": trial,
            **params,
            "val_rmse": metrics["rmse"],
            "val_mae": metrics["mae"],
            "val_hr@10": ranking_validation_metrics["hr@10"],
            "val_ndcg@10": ranking_validation_metrics["ndcg@10"],
        }
        trial_results.append(result)
        print(
            f"[Tuning] {trial}/{args.trials} {params} "
            f"val_RMSE={metrics['rmse']:.4f} "
            f"val_NDCG@10={ranking_validation_metrics['ndcg@10']:.4f}"
        )
        if (
            best_result is None
            or result["val_ndcg@10"] > best_result["val_ndcg@10"]
        ):
            best_result = result

    best_params = {
        key: best_result[key]
        for key in ("neighbors", "shrinkage", "min_common")
    }
    final_model = ItemKNN(num_users, num_items).fit(
        pd.concat([train_df, validation_df], ignore_index=True),
        positive_threshold=positive_threshold,
    )
    rating_test_metrics = rating_metrics(final_model, test_df, best_params)
    ranking_metrics = evaluate_ranking(
        final_model, ranking_test, test_negatives, seen_index, torch.device("cpu")
    )
    metrics = {
        **rating_test_metrics,
        "hr@10": ranking_metrics["hr@10"],
        "ndcg@10": ranking_metrics["ndcg@10"],
    }
    checkpoint_path = output_dir / "itemknn_model.npz"
    final_model.save(checkpoint_path, **best_params)
    pd.DataFrame(trial_results).to_csv(output_dir / "tuning_results.csv", index=False)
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
                "model": "itemknn",
                "selected_trial": best_result["trial"],
                "best_params": best_params,
                "best_validation_rmse": best_result["val_rmse"],
                "best_validation_mae": best_result["val_mae"],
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
        f"[Selected] {best_params} "
        f"val_NDCG@10={best_result['val_ndcg@10']:.4f}"
    )
    print(
        f"[Test] RMSE={metrics['rmse']:.4f} MAE={metrics['mae']:.4f} "
        f"HR@10={metrics['hr@10']:.4f} NDCG@10={metrics['ndcg@10']:.4f}"
    )
    print(f"Saved ItemKNN results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
