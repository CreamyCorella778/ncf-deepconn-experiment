import unittest
from unittest.mock import patch

import pandas as pd

from data.preprocess import clean_amazon_reviews, load_amazon_reviews_hf


class AmazonPreprocessingTests(unittest.TestCase):
    def test_loader_filters_year_verified_purchase_and_missing_fields(self):
        class FakeDataset:
            column_names = [
                "user_id",
                "parent_asin",
                "rating",
                "timestamp",
                "text",
                "verified_purchase",
            ]

            def __init__(self):
                self.rows = [
                    {
                        "user_id": "u1",
                        "parent_asin": "i1",
                        "rating": 5.0,
                        "timestamp": 1672531200000,
                        "text": "Great book",
                        "verified_purchase": True,
                    },
                    {
                        "user_id": "u2",
                        "parent_asin": "i2",
                        "rating": 5.0,
                        "timestamp": 1672531200000,
                        "text": "Unverified",
                        "verified_purchase": False,
                    },
                    {
                        "user_id": "u3",
                        "parent_asin": "i3",
                        "rating": 4.0,
                        "timestamp": 1704067200000,
                        "text": "Wrong year",
                        "verified_purchase": True,
                    },
                    {
                        "user_id": "u4",
                        "parent_asin": "i4",
                        "rating": None,
                        "timestamp": 1672531200000,
                        "text": "No rating",
                        "verified_purchase": True,
                    },
                    {
                        "user_id": "u5",
                        "parent_asin": "i5",
                        "rating": 3.0,
                        "timestamp": 1672531200000,
                        "text": " ",
                        "verified_purchase": True,
                    },
                ]

            def filter(self, predicate):
                self.rows = [row for row in self.rows if predicate(row)]
                return self

            def select_columns(self, columns):
                self.column_names = columns
                self.rows = [
                    {key: row[key] for key in columns} for row in self.rows
                ]
                return self

            def select(self, indices):
                self.rows = [self.rows[index] for index in indices]
                return self

            def to_pandas(self):
                return pd.DataFrame(self.rows)

            def __len__(self):
                return len(self.rows)

        with patch(
            "data.preprocess.load_dataset", return_value=FakeDataset()
        ) as load_dataset_mock, patch("builtins.print"):
            result = load_amazon_reviews_hf(
                category="Books",
                amazon_year=2023,
                verified_only=True,
                require_review_text=True,
            )

        self.assertEqual(
            load_dataset_mock.call_args.args[0], "McAuley-Lab/Amazon-Reviews-2023"
        )
        self.assertEqual(result["user_id"].tolist(), ["u1"])
        self.assertNotIn("verified_purchase", result.columns)

    def test_cleaning_drops_incomplete_non_english_and_empty_reviews(self):
        reviews = pd.DataFrame(
            {
                "rating": [5.0, 4.0, 3.0, None, 2.0],
                "review_text": [
                    "The <b>camera</b> is https://example.com fantastic!",
                    "Это не английский отзыв",
                    "the and is",
                    "Missing rating",
                    None,
                ],
            }
        )

        with patch("builtins.print"):
            result = clean_amazon_reviews(reviews)

        self.assertEqual(result["rating"].tolist(), [5.0])
        self.assertEqual(result["review_text"].tolist(), ["camera fantastic"])


if __name__ == "__main__":
    unittest.main()
