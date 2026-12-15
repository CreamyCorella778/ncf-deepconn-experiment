import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from predict_amazon_targets import (
    TARGET_COUNT,
    _load_interactions,
    _load_or_sample_targets,
)


class PredictAmazonTargetsTests(unittest.TestCase):
    def setUp(self):
        self.encoder = LabelEncoder().fit(
            [f"asin-{index:02d}" for index in range(25)]
        )

    def test_samples_and_reuses_ten_original_item_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            target_path = Path(directory) / "targets.json"
            first = _load_or_sample_targets(
                target_path, self.encoder, 17, False, "random", None
            )
            reused = _load_or_sample_targets(
                target_path, self.encoder, 999, False, "random", None
            )

            self.assertEqual(len(first), TARGET_COUNT)
            self.assertEqual(len({target["item_idx"] for target in first}), TARGET_COUNT)
            self.assertEqual(first, reused)
            saved = json.loads(target_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["items"], first)
            self.assertTrue(all(target["item_id"].startswith("asin-") for target in first))

    def test_loads_interactions_from_all_rating_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            split_data = (
                ("train.parquet", [0, 1], [3, 4]),
                ("validation.parquet", [2], [5]),
                ("test.parquet", [6, 7], [8, 9]),
            )
            for filename, users, items in split_data:
                pd.DataFrame({"user_idx": users, "item_idx": items}).to_parquet(
                    data_dir / filename, index=False
                )

            users, items = _load_interactions(
                data_dir, tuple(filename for filename, _, _ in split_data)
            )

        np.testing.assert_array_equal(users, [0, 1, 2, 6, 7])
        np.testing.assert_array_equal(items, [3, 4, 5, 8, 9])

    def test_resamples_saved_targets_that_do_not_match_current_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            target_path = Path(directory) / "targets.json"
            target_path.write_text(
                json.dumps(
                    {
                        "dataset": "amazon",
                        "items": [
                            {"item_idx": 100 + index, "item_id": f"old-{index}"}
                            for index in range(TARGET_COUNT)
                        ],
                    }
                ),
                encoding="utf-8",
            )

            targets = _load_or_sample_targets(
                target_path, self.encoder, 17, False, "random", None
            )
            reused = _load_or_sample_targets(
                target_path, self.encoder, 999, False, "random", None
            )
            saved = json.loads(target_path.read_text(encoding="utf-8"))

        self.assertEqual(len(targets), TARGET_COUNT)
        self.assertEqual(targets, reused)
        self.assertTrue(
            all(
                target["item_id"]
                == self.encoder.inverse_transform([target["item_idx"]])[0]
                for target in targets
            )
        )
        self.assertEqual(saved["items"], targets)


if __name__ == "__main__":
    unittest.main()
