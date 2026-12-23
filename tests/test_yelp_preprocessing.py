import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data.preprocess import load_yelp_reviews


class YelpPreprocessingTests(unittest.TestCase):
    def test_loader_keeps_reviews_inside_the_selected_year_range(self):
        reviews = [
            {
                "user_id": "u1",
                "business_id": "b1",
                "stars": 5,
                "date": "2018-12-31 23:59:59",
            },
            {
                "user_id": "u2",
                "business_id": "b2",
                "stars": 4,
                "date": "2019-01-01 00:00:00",
            },
            {
                "user_id": "u3",
                "business_id": "b3",
                "stars": 3,
                "date": "2022-12-31 23:59:59",
            },
            {
                "user_id": "u4",
                "business_id": "b4",
                "stars": 2,
                "date": "2023-01-01 00:00:00",
            },
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.json"
            path.write_text(
                "\n".join(json.dumps(review) for review in reviews),
                encoding="utf-8",
            )

            with patch("builtins.print"):
                result = load_yelp_reviews(str(path))

        self.assertEqual(result["user_id"].tolist(), ["u2", "u3"])

    def test_max_records_still_limits_input_lines_before_year_filter(self):
        reviews = [
            {
                "user_id": "u1",
                "business_id": "b1",
                "stars": 5,
                "date": "2018-12-31 23:59:59",
            },
            {
                "user_id": "u2",
                "business_id": "b2",
                "stars": 4,
                "date": "2019-01-01 00:00:00",
            },
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviews.json"
            path.write_text(
                "\n".join(json.dumps(review) for review in reviews),
                encoding="utf-8",
            )

            with patch("builtins.print"):
                result = load_yelp_reviews(str(path), max_records=1)

        self.assertTrue(result.empty)


if __name__ == "__main__":
    unittest.main()
