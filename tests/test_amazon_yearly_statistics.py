import unittest
from unittest.mock import patch

import pandas as pd

from data.amazon_yearly_statistics import summarize_by_year
from data.preprocess import (
    clean_and_deduplicate,
    load_amazon_reviews_hf,
    normalize_amazon_schema,
)


class AmazonYearlyStatisticsTests(unittest.TestCase):
    def test_interaction_only_loader_excludes_large_review_text_column(self):
        class FakeDataset:
            column_names = [
                "user_id",
                "parent_asin",
                "rating",
                "timestamp",
                "text",
            ]

            def select_columns(self, columns):
                self.selected_columns = columns
                return self

            def to_pandas(self):
                self.assert_no_text_column()
                return pd.DataFrame(
                    {
                        "user_id": ["u1"],
                        "parent_asin": ["i1"],
                        "rating": [5.0],
                        "timestamp": [1609459200000],
                    }
                )

            def assert_no_text_column(self):
                if "text" in self.selected_columns:
                    raise AssertionError("review text should not be loaded")

        dataset = FakeDataset()
        with patch(
            "data.preprocess.load_dataset", return_value=dataset
        ), patch("builtins.print"):
            raw = load_amazon_reviews_hf(
                category="Books", include_review_text=False
            )

        with patch("builtins.print"):
            cleaned = clean_and_deduplicate(normalize_amazon_schema(raw))
        self.assertEqual(len(cleaned), 1)

    def test_counts_unique_users_items_and_interactions_per_year(self):
        interactions = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u2", "u1", "u3"],
                "item_id": ["i1", "i2", "i1", "i1", "i3"],
                "timestamp": [
                    1609459199000,  # 2020-12-31 UTC
                    1609459200000,  # 2021-01-01 UTC
                    1622505600000,  # 2021-06-01 UTC
                    1640995200000,  # 2022-01-01 UTC
                    None,
                ],
            }
        )

        result = summarize_by_year(interactions)

        self.assertEqual(
            result.to_dict("records"),
            [
                {"year": 2020, "users": 1, "items": 1, "interactions": 1},
                {"year": 2021, "users": 2, "items": 2, "interactions": 2},
                {"year": 2022, "users": 1, "items": 1, "interactions": 1},
            ],
        )

if __name__ == "__main__":
    unittest.main()
