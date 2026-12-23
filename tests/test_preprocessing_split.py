import unittest

import pandas as pd

from data.preprocess import split_random_8_1_1


class RandomSplitTests(unittest.TestCase):
    def setUp(self):
        self.interactions = pd.DataFrame(
            {
                "user_idx": range(100),
                "item_idx": range(100, 200),
                "rating": [float(index % 5 + 1) for index in range(100)],
                "timestamp": range(200, 300),
                "review_text": ["unused"] * 100,
            }
        )

    def test_split_is_random_complete_disjoint_and_eight_one_one(self):
        train, validation, test = split_random_8_1_1(self.interactions)

        self.assertEqual((len(train), len(validation), len(test)), (80, 10, 10))
        combined = pd.concat([train, validation, test])
        self.assertEqual(len(combined), len(self.interactions))
        self.assertEqual(combined.index.nunique(), len(self.interactions))
        self.assertEqual(list(train.columns), [
            "user_idx",
            "item_idx",
            "rating",
            "timestamp",
        ])

    def test_split_is_reproducible_for_the_same_seed(self):
        first = split_random_8_1_1(self.interactions, seed=7)
        second = split_random_8_1_1(self.interactions, seed=7)

        for first_split, second_split in zip(first, second):
            pd.testing.assert_frame_equal(first_split, second_split)


if __name__ == "__main__":
    unittest.main()
