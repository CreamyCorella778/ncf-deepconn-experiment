"""Run and compare PMF and CDL under shared evaluation conditions."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
NCF_DIR = SCRIPT_DIR.parent / "NCF"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(NCF_DIR) not in sys.path:
    sys.path.insert(0, str(NCF_DIR))

from baseline_utils import (
    load_dataset_splits,
    normalize_dataset_name,
    prepare_ranking_evaluation,
)

MODEL_SCRIPTS = {
    "pmf": SCRIPT_DIR / "pmf.py",
    "cdl": SCRIPT_DIR / "cdl.py",
}
PMF_DEFAULT_TRIALS = 20
COMPARISON_FIELDS = (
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
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run and compare PMF and CDL with identical splits and "
            "sampled ranking candidates."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=("amazon", "amazon-books", "amazon_books", "yelp"),
        default="amazon",
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ratings-file", default="ratings.dat")
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument(
        "--pmf-trials",
        type=int,
        default=PMF_DEFAULT_TRIALS,
        help="PMF grid configurations to evaluate (default: all 20).",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-seed", type=int, default=42)
    parser.add_argument("--positive-threshold", type=float, default=4.0)
    parser.add_argument("--cdl-max-features", type=int, default=2000)
    parser.add_argument("--cdl-min-df", type=int, default=2)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Results root (default: baselines-verification/DeepCoNN/results).",
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Compare existing training_summary.json files without rerunning models.",
    )
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("--trials, --epochs, and --patience must be positive.")
    if not 1 <= args.pmf_trials <= PMF_DEFAULT_TRIALS:
        parser.error(
            f"--pmf-trials must be between 1 and {PMF_DEFAULT_TRIALS}."
        )
    if not 1.0 <= args.positive_threshold <= 5.0:
        parser.error("--positive-threshold must be in [1, 5].")
    if args.cdl_max_features < 1 or args.cdl_min_df < 1:
        parser.error("--cdl-max-features and --cdl-min-df must be positive.")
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
        missing_metrics = {"rmse", "mae", "hr@10", "ndcg@10"}.difference(
            summary.get("metrics", {})
        )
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
    prepare_ranking_evaluation(
        experiment,
        args.positive_threshold,
        args.negative_seed,
        test_negatives_file,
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
            str(args.pmf_trials if model_name == "pmf" else args.trials),
            "--epochs",
            str(args.epochs),
            "--patience",
            str(args.patience),
            "--seed",
            str(args.seed),
            "--negative-seed",
            str(args.negative_seed),
            "--positive-threshold",
            str(args.positive_threshold),
            "--device",
            args.device,
            "--output-dir",
            str(dataset_root / model_name),
            "--test-negatives-file",
            str(test_negatives_file),
        ]
        if args.data_dir is not None:
            command.extend(["--data-dir", str(args.data_dir)])
        if model_name == "cdl":
            command.extend(
                [
                    "--max-features",
                    str(args.cdl_max_features),
                    "--min-df",
                    str(args.cdl_min_df),
                ]
            )
        print(f"\n{'=' * 72}\nRunning {model_name.upper()}: {' '.join(command)}")
        subprocess.run(command, cwd=ROOT, check=True)


def save_comparison(dataset_root, summaries, conditions):
    rows = []
    for model_name, summary in summaries.items():
        rows.append(
            {
                "model": model_name,
                **summary["metrics"],
                "selected_trial": summary.get("selected_trial"),
                "best_params": json.dumps(
                    summary.get("best_params", {}), sort_keys=True
                ),
            }
        )
    columns = [
        "model",
        "hr@10",
        "ndcg@10",
        "mae",
        "rmse",
        "selected_trial",
        "best_params",
    ]
    output = pd.DataFrame(rows)[columns]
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
        key
        for key, value in expected_conditions.items()
        if conditions[key] != value
    ]
    if mismatches:
        raise ValueError(
            "Stored model runs do not match this comparison request: "
            + ", ".join(mismatches)
        )
    save_comparison(dataset_root, summaries, conditions)


if __name__ == "__main__":
    main()
