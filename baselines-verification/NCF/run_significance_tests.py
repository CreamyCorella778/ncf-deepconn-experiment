"""Multi-seed re-runs with frozen hyperparameters + statistical significance tests.

Place this file next to movielens.py / itemknn.py / bpr.py / baseline_utils.py.

    python run_significance_tests.py --dataset all --device cuda

Hyperparameters and epoch counts are read from
results/<dataset>/<model>/training_summary.json. Nothing is re-tuned and no
validation early stopping is used (final training is on train + validation).
Each (model, seed) run is a separate child process of this script.
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from baseline_utils import DATASETS, hash_frame, hash_negative_samples
from compare_models import load_summaries, validate_conditions

MODELS = ("ncf", "itemknn", "bpr")
METRICS = ("hr@10", "ndcg@10", "mae", "rmse")
TEST_METRICS = ("hr@10", "ndcg@10")
DEFAULT_SEEDS = "42,100,2024,7,999"
REPRODUCTION_TOLERANCE = 0.005


# --------------------------------------------------------------------------
# Child process: train one model with one seed, evaluate on the fixed test set
# --------------------------------------------------------------------------
def run_worker(args):
    import torch

    from baseline_utils import (
        evaluate_ranking,
        load_dataset_splits,
        prepare_ranking_evaluation,
    )

    dataset, model_name, seed = args.dataset, args.model, args.worker_seed
    dataset_root = args.results_dir / dataset
    summary = load_summaries(dataset_root)[model_name]
    params = summary["best_params"]
    threshold = summary["positive_threshold"]

    data_dir = Path(summary["data_dir"])
    if not data_dir.is_dir():
        print(f"[Warning] {data_dir} not found; using the default data directory.")
        data_dir = None

    # The experiment seed stays at the tuning seed: it selects the test positives.
    # The multi-seed value only drives model initialisation and training.
    experiment = load_dataset_splits(
        dataset, data_dir, args.ratings_file, summary["seed"]
    )
    if experiment["split_signature"] != summary["split_signature"]:
        raise ValueError("Data split differs from the one used for tuning.")

    seen_index, test_positives, negatives = prepare_ranking_evaluation(
        experiment,
        threshold,
        summary["negative_seed"],
        dataset_root / "evaluation" / "test_negatives.json",
    )
    if hash_frame(test_positives) != summary["test_positives_signature"]:
        raise ValueError(
            "Test positives differ from the tuning run "
            "(check data and numpy/pandas versions)."
        )

    train_df = experiment["train"]
    validation_df = experiment["validation"]
    test_df = experiment["test"]
    num_users, num_items = experiment["num_users"], experiment["num_items"]
    train_val = pd.concat([train_df, validation_df], ignore_index=True)
    train_pos = train_df[train_df["rating"] >= threshold].reset_index(drop=True)
    val_pos = validation_df[validation_df["rating"] >= threshold].reset_index(
        drop=True
    )

    if model_name == "itemknn":
        import itemknn

        device = torch.device("cpu")
        model = itemknn.ItemKNN(num_users, num_items).fit(
            train_val, positive_threshold=threshold
        )
        # rating_metrics() also builds the similarity matrix used for ranking.
        rating = itemknn.rating_metrics(model, test_df, params)
    else:
        from src.utils import get_device

        device = get_device(args.device)
        if model_name == "bpr":
            import bpr

            model = bpr.train_final_model(
                train_pos,
                val_pos,
                bpr.build_seen_items_by_user(train_val, num_users),
                params,
                summary["best_epoch"],
                num_users,
                num_items,
                device,
                seed,
            )
            calibration = bpr.fit_score_calibration(model, train_val, device)
            rating = bpr.evaluate_calibrated_ratings(
                model, test_df, calibration, device
            )
        else:
            import movielens as ncf

            pretrain = summary["pretrain_best_epochs"]
            with tempfile.TemporaryDirectory() as temp_dir:
                model = ncf.train_final_model(
                    train_pos,
                    val_pos,
                    ncf.build_seen_items_by_user(train_val, num_users),
                    num_items,
                    params,
                    summary["best_epoch"],
                    num_users,
                    device,
                    seed,
                    Path(temp_dir) / "ncf.pt",
                    (pretrain["gmf"], pretrain["mlp"]),
                )
            calibration = ncf.fit_score_calibration(model, train_val, device)
            rating = ncf.evaluate_calibrated_ratings(
                model, test_df, calibration, device
            )

    ranking = evaluate_ranking(
        model, test_positives, negatives, seen_index, device
    )
    result = {
        "hr@10": float(ranking["hr@10"]),
        "ndcg@10": float(ranking["ndcg@10"]),
        "mae": float(rating["mae"]),
        "rmse": float(rating["rmse"]),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError(f"Non-finite metrics: {result}")
    args.worker_output.write_text(json.dumps(result), encoding="utf-8")


# --------------------------------------------------------------------------
# Parent process
# --------------------------------------------------------------------------
def preflight(results_dir, dataset):
    """Fail before any training if reports or the candidate pool are wrong."""
    dataset_root = results_dir / dataset
    summaries = load_summaries(dataset_root)
    conditions = validate_conditions(summaries)
    if conditions["dataset"] != dataset:
        raise ValueError(f"Reports under {dataset_root} are for another dataset.")

    required = {
        "ncf": ("best_params", "best_epoch", "pretrain_best_epochs"),
        "bpr": ("best_params", "best_epoch"),
        "itemknn": ("best_params",),
    }
    for model_name, keys in required.items():
        missing = [key for key in keys if key not in summaries[model_name]]
        if missing:
            raise ValueError(f"{dataset}/{model_name} report lacks: {missing}")

    negatives_path = dataset_root / "evaluation" / "test_negatives.json"
    if not negatives_path.is_file():
        raise FileNotFoundError(f"Missing fixed candidate pool: {negatives_path}")
    raw = json.loads(negatives_path.read_text(encoding="utf-8"))
    signature = hash_negative_samples({int(k): v for k, v in raw.items()})
    if signature != conditions["negative_samples_signature"]:
        raise ValueError(
            f"{negatives_path} is not the candidate pool recorded in the reports."
        )
    return summaries


def run_child(args, dataset, model_name, seed, log_dir):
    log_path = log_dir / f"{model_name}_seed{seed}.log"
    with tempfile.TemporaryDirectory() as temp_dir:
        output = Path(temp_dir) / "result.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--dataset", dataset,
            "--device", args.device,
            "--results-dir", str(args.results_dir),
            "--ratings-file", args.ratings_file,
            "--model", model_name,
            "--worker-seed", str(seed),
            "--worker-output", str(output),
        ]
        print(f"[Run] {dataset} | {model_name} | seed={seed} (log: {log_path})",
              flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT
            )
        if process.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")
            tail = "\n".join(tail.splitlines()[-30:])
            raise RuntimeError(
                f"{dataset}/{model_name} seed={seed} failed with exit code "
                f"{process.returncode}. Full log: {log_path}\n{tail}"
            )
        if not output.is_file():
            raise RuntimeError(f"No result produced; see {log_path}")
        return json.loads(output.read_text(encoding="utf-8"))


def collect_results(args, dataset, output_dir):
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    def save():
        pd.DataFrame(rows, columns=["dataset", "model", "seed", *METRICS]).to_csv(
            output_dir / "raw_seed_results.csv", index=False
        )

    for model_name in MODELS:
        cached = None
        for seed in args.seeds:
            # ItemKNN has no randomness: train once, repeat the row per seed.
            if model_name == "itemknn" and cached is not None:
                result = cached
            else:
                result = run_child(args, dataset, model_name, seed, log_dir)
                cached = result
            rows.append(
                {"dataset": dataset, "model": model_name, "seed": seed, **result}
            )
            save()
    return pd.DataFrame(rows)


def check_reproduction(raw, summaries):
    """Compare the run at the tuning seed with the metrics in the reports."""
    checks = []
    for model_name, summary in summaries.items():
        row = raw[(raw["model"] == model_name) & (raw["seed"] == summary["seed"])]
        if row.empty:
            continue
        for metric in METRICS:
            difference = float(row.iloc[0][metric]) - summary["metrics"][metric]
            checks.append(
                {"model": model_name, "metric": metric, "difference": difference}
            )
            if abs(difference) > REPRODUCTION_TOLERANCE:
                print(
                    f"[Warning] {model_name} {metric} at seed {summary['seed']} "
                    f"differs from its report by {difference:+.4f}."
                )
    return checks


def describe(raw, dataset):
    rows = []
    for model_name in MODELS:
        group = raw[raw["model"] == model_name]
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            constant = np.ptp(values) <= 1e-12
            mean = float(values.mean())
            std = 0.0 if constant else float(values.std(ddof=1))
            rows.append(
                {
                    "dataset": dataset,
                    "model": model_name,
                    "metric": metric,
                    "n_seeds": len(values),
                    "mean": mean,
                    "std": std,
                    "mean±std": f"{mean:.4f} ± {std:.4f}",
                }
            )
    return pd.DataFrame(rows)


def significance_label(p_value):
    if not math.isfinite(p_value):
        return "n/a"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def run_tests(raw, dataset):
    rows = []
    pivot = {m: raw.pivot(index="seed", columns="model", values=m)
             for m in TEST_METRICS}
    for baseline in ("bpr", "itemknn"):
        for metric in TEST_METRICS:
            a = pivot[metric]["ncf"].to_numpy(dtype=float)
            b = pivot[metric][baseline].to_numpy(dtype=float)
            # Rounding removes float noise that would break ties and zeros.
            diff = np.round(a - b, 12)
            n = len(diff)
            constant_diff = np.ptp(diff) <= 1e-12
            constant_baseline = np.ptp(b) <= 1e-12

            notes = []
            if constant_baseline:
                notes.append(f"{baseline} has std=0 across seeds")

            if constant_diff:
                dz = 0.0 if diff[0] == 0 else math.nan
            else:
                dz = float(diff.mean() / diff.std(ddof=1))
            pooled = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            d_pooled = float(diff.mean() / pooled) if pooled > 1e-12 else math.nan

            base = {
                "dataset": dataset,
                "comparison": f"ncf_vs_{baseline}",
                "metric": metric,
                "n": n,
                "mean_ncf": float(a.mean()),
                "mean_baseline": float(b.mean()),
                "mean_diff": float(diff.mean()),
                "cohens_dz": dz,
                "cohens_d_pooled": d_pooled,
            }

            def add(test, statistic, p_value, extra=()):
                rows.append(
                    {
                        **base,
                        "test": test,
                        "statistic": float(statistic),
                        "p_value": float(p_value),
                        "significance": significance_label(float(p_value)),
                        "note": "; ".join([*notes, *extra]),
                    }
                )

            # t-tests are undefined when the differences have zero variance.
            if constant_diff:
                reason = ("all differences are zero" if diff[0] == 0 else
                          "differences have zero variance; t-test undefined")
                p = 1.0 if diff[0] == 0 else math.nan
                add("paired_t", math.nan, p, [reason])
            else:
                result = stats.ttest_rel(a, b)
                add("paired_t", result.statistic, result.pvalue)

            # Wilcoxon: exact distribution, so small n is never approximated.
            nonzero = diff[diff != 0]
            if len(nonzero) == 0:
                add("wilcoxon", math.nan, 1.0, ["all differences are zero"])
            else:
                result = stats.wilcoxon(
                    nonzero, method="exact" if len(nonzero) <= 25 else "auto"
                )
                min_p = 2.0 ** (1 - len(nonzero))
                extra = []
                if min_p >= 0.05:
                    extra.append(
                        f"smallest possible two-sided p with n={len(nonzero)} "
                        f"is {min_p:.4f}; cannot reach p<0.05"
                    )
                add("wilcoxon", result.statistic, result.pvalue, extra)

            if constant_baseline:
                if np.ptp(a) <= 1e-12:
                    add("one_sample_t", math.nan, math.nan,
                        ["NCF also has std=0; test undefined"])
                else:
                    result = stats.ttest_1samp(a, popmean=b[0])
                    add("one_sample_t", result.statistic, result.pvalue,
                        ["equivalent to the paired t-test here"])
    return pd.DataFrame(rows)


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def process_dataset(args, dataset, summaries):
    output_dir = args.results_dir / dataset / "significance"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = collect_results(args, dataset, output_dir)
    checks = check_reproduction(raw, summaries)
    summary_stats = describe(raw, dataset)
    tests = run_tests(raw, dataset)

    summary_stats.to_csv(output_dir / "summary_stats.csv", index=False)
    tests.to_csv(output_dir / "pairwise_tests.csv", index=False)
    report = {
        "dataset": dataset,
        "seeds": args.seeds,
        "candidate_pool_signature":
            summaries["ncf"]["negative_samples_signature"],
        "frozen_configs": {
            name: {
                key: summary[key]
                for key in ("best_params", "best_epoch", "pretrain_best_epochs")
                if key in summary
            }
            for name, summary in summaries.items()
        },
        "notes": [
            "Pairs are seeds: tests measure training randomness only, not "
            "variation across test users.",
            "ItemKNN is deterministic: trained once and repeated for each seed.",
            "p-values are not corrected for multiple comparisons.",
        ],
        "reproduction_check": checks,
        "summary_stats": summary_stats.to_dict(orient="records"),
        "pairwise_tests": tests.to_dict(orient="records"),
    }
    (output_dir / "significance_report.json").write_text(
        json.dumps(json_safe(report), indent=2, ensure_ascii=False,
                   allow_nan=False),
        encoding="utf-8",
    )

    print(f"\n=== {dataset}: Mean ± Std over {len(args.seeds)} seeds ===")
    table = summary_stats.pivot(index="model", columns="metric", values="mean±std")
    print(table.loc[list(MODELS), list(METRICS)].to_string())
    print(f"\n=== {dataset}: p-values (NCF vs baseline) ===")
    shown = tests[["comparison", "metric", "test", "mean_diff", "p_value",
                   "significance", "cohens_dz"]]
    print(shown.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("* p<0.05  ** p<0.01  *** p<0.001  ns: not significant")
    if len(args.seeds) < 6:
        print("Note: with fewer than 6 seeds the exact Wilcoxon test "
              "cannot reach p<0.05.")
    print(f"Saved to {output_dir}\n")


def parse_seeds(text):
    try:
        seeds = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("--seeds must be comma-separated integers")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise argparse.ArgumentTypeError(
            "--seeds needs at least 2 distinct non-negative integers"
        )
    return seeds


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, choices=(*DATASETS, "all"))
    parser.add_argument("--seeds", type=parse_seeds, default=DEFAULT_SEEDS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--results-dir", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--ratings-file", default="ratings.dat")
    # Internal arguments for child processes.
    parser.add_argument("--model", choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument("--worker-seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.results_dir = args.results_dir.resolve()
    return args


def main():
    args = parse_args()
    if args.model is not None:
        run_worker(args)
        return
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("[Error] --device cuda requested, CUDA unavailable.")

    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    try:
        # Check every dataset first, so a bad report fails before hours of runs.
        all_summaries = {d: preflight(args.results_dir, d) for d in datasets}
        for dataset in datasets:
            process_dataset(args, dataset, all_summaries[dataset])
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"[Error] {error}")


if __name__ == "__main__":
    main()
