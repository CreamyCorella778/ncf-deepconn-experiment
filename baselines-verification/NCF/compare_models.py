"""Run or compare NCF, ItemKNN, and BPR under shared evaluation conditions."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from baseline_utils import (
    TRAINING_PROTOCOL_VERSION,
    build_train_validation_seen_index,
    default_positive_threshold,
    get_or_create_negative_samples,
    load_dataset_splits,
    normalize_dataset_name,
    prepare_ranking_evaluation,
    ranking_positives,
)

MODEL_SCRIPTS = {
    "ncf": SCRIPT_DIR / "movielens.py",
    "itemknn": SCRIPT_DIR / "itemknn.py",
    "bpr": SCRIPT_DIR / "bpr.py",
}
COMPARISON_FIELDS = (
    "training_protocol",
    "dataset",
    "data_dir",
    "seed",
    "split_signature",
    "num_users",
    "num_items",
    "split_sizes",
    "positive_threshold",
    "test_positive_count",
    "test_positive_users",
    "test_positives_signature",
    "ranking_k",
    "negatives_per_positive",
    "negative_seed",
    "negative_samples_signature",
    "validation_negative_samples_signature",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run and compare all three recommenders using identical splits "
            "and sampled ranking candidates."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=("movielens", "amazon", "amazon-books", "amazon_books", "yelp"),
        default="movielens",
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ratings-file", default="ratings.dat")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-seed", type=int, default=42)
    parser.add_argument("--positive-threshold", type=float)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Results root (default: baselines-verification/NCF/results).",
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Compare existing training_summary.json files without rerunning models.",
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
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            parser.error("--device cuda was requested, but CUDA is unavailable.")
    return args


def load_summaries(dataset_root):
    summaries = {}
    for model_name in MODEL_SCRIPTS:
        summary_path = dataset_root / model_name / "training_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(
                f"Missing {summary_path}; run the model or use the comparison "
                "runner without --compare-only."
            )
        with summary_path.open("r", encoding="utf-8") as file:
            summaries[model_name] = json.load(file)
        if summaries[model_name].get("model") != model_name:
            raise ValueError(f"Unexpected model name in {summary_path}.")
    return summaries


def validate_conditions(summaries):
    reference_name = next(iter(summaries))
    reference = summaries[reference_name]
    if reference.get("training_protocol") != TRAINING_PROTOCOL_VERSION:
        raise ValueError(
            "Stored summaries do not use the current training/evaluation "
            "protocol; rerun all three models before comparing."
        )
    for model_name, summary in summaries.items():
        mismatches = [
            field
            for field in COMPARISON_FIELDS
            if summary.get(field) != reference.get(field)
        ]
        if mismatches:
            raise ValueError(
                f"{model_name} was not evaluated under the same conditions as "
                f"{reference_name}; mismatched fields: {', '.join(mismatches)}."
            )
        metrics = summary.get("metrics", {})
        missing_metrics = {"rmse", "mae", "hr@10", "ndcg@10"}.difference(metrics)
        if missing_metrics:
            raise ValueError(
                f"{model_name} summary is missing metrics: "
                f"{', '.join(sorted(missing_metrics))}."
            )
    return {field: reference[field] for field in COMPARISON_FIELDS}


def run_models(args, dataset, dataset_root):
    experiment = load_dataset_splits(
        dataset, args.data_dir, args.ratings_file, args.seed
    )
    evaluation_root = dataset_root / "evaluation"
    test_negatives_file = evaluation_root / "test_negatives.json"
    seen_index, _, _ = prepare_ranking_evaluation(
        experiment,
        args.positive_threshold,
        args.negative_seed,
        test_negatives_file,
    )
    validation_positives = ranking_positives(
        experiment["validation"],
        args.positive_threshold,
        args.seed + 1,
    )
    validation_seen_index = build_train_validation_seen_index(experiment)
    validation_negatives_file = evaluation_root / "validation_negatives_train_val.json"
    get_or_create_negative_samples(
        validation_positives,
        validation_seen_index,
        args.negative_seed + 1,
        validation_negatives_file,
    )

    for model_name, script_path in MODEL_SCRIPTS.items():
        command = [
            sys.executable,
            str(script_path),
            "--dataset",
            dataset,
            "--ratings-file",
            args.ratings_file,
            "--trials",
            str(args.trials),
            "--seed",
            str(args.seed),
            "--negative-seed",
            str(args.negative_seed),
            "--positive-threshold",
            str(args.positive_threshold),
            "--output-dir",
            str(dataset_root / model_name),
            "--test-negatives-file",
            str(test_negatives_file),
        ]
        if args.data_dir is not None:
            command.extend(["--data-dir", str(args.data_dir)])
        command.extend(
            [
                "--validation-negatives-file",
                str(validation_negatives_file),
            ]
        )
        if model_name in {"ncf", "bpr"}:
            command.extend(
                [
                    "--epochs",
                    str(args.epochs),
                    "--patience",
                    str(args.patience),
                    "--device",
                    args.device,
                ]
            )
        if model_name == "ncf":
            command.extend(
                ["--pretrain-epochs", str(args.pretrain_epochs)]
            )
        print(f"\n{'=' * 72}\nRunning {model_name.upper()}: {' '.join(command)}")
        subprocess.run(command, cwd=ROOT, check=True)


def save_comparison(dataset_root, summaries, conditions):
    rows = []
    for model_name, summary in summaries.items():
        row = {
            "model": model_name,
            **summary["metrics"],
            "selected_trial": summary.get("selected_trial"),
            "best_params": json.dumps(summary.get("best_params", {}), sort_keys=True),
        }
        rows.append(row)
    output = pd.DataFrame(rows)[
        ["model", "hr@10", "ndcg@10", "mae", "rmse", "selected_trial", "best_params"]
    ]
    csv_path = dataset_root / "comparison.csv"
    output.to_csv(csv_path, index=False)
    json_path = dataset_root / "comparison.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "conditions": conditions,
                "results": rows,
                "comparison_csv": str(csv_path.resolve()),
            },
            file,
            indent=2,
        )
    print("\nComparison (same test split and sampled candidates):")
    print(output[["model", "hr@10", "ndcg@10", "mae", "rmse"]].to_string(index=False))
    print(f"Saved comparison to {csv_path.resolve()} and {json_path.resolve()}")


def main():
    args = parse_args()
    dataset = normalize_dataset_name(args.dataset)
    if args.positive_threshold is None:
        args.positive_threshold = default_positive_threshold(dataset)
    output_root = args.output_dir or (SCRIPT_DIR / "results")
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    dataset_root = output_root / dataset
    dataset_root.mkdir(parents=True, exist_ok=True)

    if not args.compare_only:
        run_models(args, dataset, dataset_root)
    summaries = load_summaries(dataset_root)
    conditions = validate_conditions(summaries)
    expected_conditions = {
        "dataset": dataset,
        "seed": args.seed,
        "negative_seed": args.negative_seed,
        "positive_threshold": args.positive_threshold,
    }
    mismatches = [
        key for key, value in expected_conditions.items() if conditions[key] != value
    ]
    if mismatches:
        raise ValueError(
            "Stored model runs do not match this comparison request: "
            + ", ".join(mismatches)
        )
    save_comparison(dataset_root, summaries, conditions)


if __name__ == "__main__":
    main()
