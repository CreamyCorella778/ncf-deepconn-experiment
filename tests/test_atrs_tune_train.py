import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ATRS_DIR = ROOT / "models" / "ATRS"
SPEC = importlib.util.spec_from_file_location(
    "atrs_tune_train", ATRS_DIR / "tune_train.py"
)
atrs_tune_train = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(atrs_tune_train)
normalize_dataset = atrs_tune_train.normalize_dataset
write_project_jsonl_gz = atrs_tune_train.write_project_jsonl_gz
INITIAL_PARAMETERS = atrs_tune_train.INITIAL_PARAMETERS
DEFAULT_PATIENCE = atrs_tune_train.DEFAULT_PATIENCE
parameters_for_trial = atrs_tune_train.parameters_for_trial
parse_args = atrs_tune_train.parse_args


def test_project_export_is_atrs_jsonl_gz_with_source_splits(tmp_path):
    splits = {
        "train": pd.DataFrame(
            {"user_idx": [0], "item_idx": [1], "rating": [4.0]}
        ),
        "validation": pd.DataFrame(
            {"user_idx": [0], "item_idx": [2], "rating": [5.0]}
        ),
        "test": pd.DataFrame(
            {"user_idx": [1], "item_idx": [1], "rating": [3.0]}
        ),
    }
    output = tmp_path / "amazon_books.jsonl.gz"
    content_hash, count = write_project_jsonl_gz(
        splits,
        user_docs={1: "user review fallback"},
        item_docs={1: "item review one", 2: "item review two"},
        output_path=output,
        max_chars=100,
    )

    with gzip.open(output, "rt", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]

    assert len(content_hash) == 64
    assert count == len(rows) == 3
    assert [row["source_split"] for row in rows] == [
        "train",
        "validation",
        "test",
    ]
    assert rows[0]["verified_purchase"] is True
    assert rows[2]["text"] == "item review one"
    assert rows[2]["rating"] == 3.0


def test_dataset_name_normalization_accepts_requested_datasets():
    assert normalize_dataset("amazon-books") == "amazon"
    assert normalize_dataset("yelp") == "yelp"


def test_first_trial_uses_atrs_initial_configuration():
    params = parameters_for_trial(1, rng=None)
    assert params == {
        "id_dim": 128,
        "num_heads": 12,
        "dropout": 0.1,
        "cnn_filters": 100,
        "cnn_kernel_size": 5,
        "ffn_dim": 2048,
        "lr": 0.001,
        "weight_decay": 0.0,
        "batch_size": 128,
    }
    assert params is not INITIAL_PARAMETERS


def test_patience_defaults_to_five(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["tune_train.py", "--dataset", "yelp"])
    args = parse_args()
    assert args.patience == DEFAULT_PATIENCE == 5
