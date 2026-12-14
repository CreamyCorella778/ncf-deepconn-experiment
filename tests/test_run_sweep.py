import unittest

from run_sweep import _model_config_path


class RunSweepTests(unittest.TestCase):
    def test_selects_existing_config_for_each_model_and_dataset(self):
        for model in ("deepconn", "ncf"):
            for dataset in ("amazon", "yelp"):
                with self.subTest(model=model, dataset=dataset):
                    config_path = _model_config_path(model, dataset)

                    self.assertTrue(config_path.is_file())
                    self.assertEqual(config_path.name, f"{model}_{dataset}.yaml")

    def test_missing_config_reports_model_and_dataset(self):
        with self.assertRaisesRegex(
            FileNotFoundError, "model 'unknown'.*dataset 'amazon'"
        ):
            _model_config_path("unknown", "amazon")


if __name__ == "__main__":
    unittest.main()
