import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder

from predict_amazon_targets import (
    TARGET_COUNT,
    _load_or_sample_targets,
    _rank_target_scores,
)


class PredictAmazonTargetsTests(unittest.TestCase):
    def setUp(self):
        self.encoder = LabelEncoder().fit(
            [f"asin-{index:02d}" for index in range(25)]
        )

    def test_samples_and_reuses_ten_original_item_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            target_path = Path(directory) / "targets.json"
            first = _load_or_sample_targets(target_path, self.encoder, 17, False)
            reused = _load_or_sample_targets(target_path, self.encoder, 999, False)

            self.assertEqual(len(first), TARGET_COUNT)
            self.assertEqual(len({target["item_idx"] for target in first}), TARGET_COUNT)
            self.assertEqual(first, reused)
            saved = json.loads(target_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["items"], first)
            self.assertTrue(all(target["item_id"].startswith("asin-") for target in first))

    def test_ranks_descending_scores_and_breaks_ties_by_item_index(self):
        scores = np.array([[0.7, 0.9, 0.9, 0.2]])
        item_indices = np.array([14, 8, 3, 5])

        ranks = _rank_target_scores(scores, item_indices)

        np.testing.assert_array_equal(ranks, [[3, 2, 1, 4]])


if __name__ == "__main__":
    unittest.main()
