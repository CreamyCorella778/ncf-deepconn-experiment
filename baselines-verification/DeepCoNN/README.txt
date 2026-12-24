PMF and CDL comparison
======================

Run both models on Amazon Books or Yelp using the same rating splits, seed,
test positives, and saved negative candidates:

    python baselines-verification/DeepCoNN/compare_models.py --dataset amazon
    python baselines-verification/DeepCoNN/compare_models.py --dataset yelp

The runner tunes and trains PMF and CDL, then writes comparison.csv and
comparison.json under baselines-verification/DeepCoNN/results/<dataset>.
Per-model checkpoints, tuning results, training summaries, and shared ranking
candidates are saved beside them. To compare completed runs without training:

    python baselines-verification/DeepCoNN/compare_models.py --dataset amazon --compare-only

PMF evaluates the full 20-configuration grid by default: latent factors
{25, 50, 100, 150, 200} crossed with regularization {0.001, 0.01, 0.1, 1.0}.
Its learning rate and batch size are held at 0.001 and 512 during that grid
search. Use --pmf-trials 1-19 for a seeded subset in the paired runner, or
--trials 1-19 when running pmf.py directly.

Both models select hyperparameters and training length by validation RMSE,
retrain on train + validation, and report test RMSE, MAE, HR@10, and NDCG@10.
CDL uses item_reviews.pkl, generated from training-only review documents.
Use --cdl-max-features and --cdl-min-df to configure its TF-IDF vocabulary.
Common options such as --trials, --epochs, --patience, --seed, --device,
--data-dir, and --output-dir apply to the paired run.
