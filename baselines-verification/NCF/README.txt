NCF, ItemKNN, and BPR comparison
================================

The scripts can use MovieLens 1M or either processed project dataset:

    python baselines-verification/NCF/compare_models.py --dataset movielens
    python baselines-verification/NCF/compare_models.py --dataset amazon
    python baselines-verification/NCF/compare_models.py --dataset yelp

For Amazon Books, use --dataset amazon (the processed data is under
data/processed/amazon). Amazon and Yelp read the project's
train_ratings.parquet, val_ratings.parquet, and test_ratings.parquet files.
MovieLens reads ml-1m/ratings.dat and creates reproducible per-user splits.

The comparison command runs all three models with the same data splits, seed,
test positives, and saved negative candidates. For each eligible test user it
chooses one random held-out rating >= 4, then ranks that item against the same
100 randomly sampled items the user never rated (101 candidates total).
HR@10 and NDCG@10 are calculated from those rankings. MAE and RMSE use every
explicit test rating. BPR's scores are mapped to the 1-5 rating scale using a
linear calibration fitted only on train + validation ratings.

The comparison writes comparison.csv and comparison.json under
baselines-verification/NCF/results/<dataset>. Per-model checkpoints, tuning
results, summaries, ID mappings (MovieLens), and the shared candidate file are
saved beside them. To compare previously completed runs without retraining:

    python baselines-verification/NCF/compare_models.py --dataset amazon --compare-only

Each model can also be run independently:

    python baselines-verification/NCF/movielens.py --dataset yelp
    python baselines-verification/NCF/itemknn.py --dataset amazon
    python baselines-verification/NCF/bpr.py --dataset movielens

Use the same --seed, --negative-seed, and --positive-threshold for independent
runs. To tune more quickly, lower --trials, --epochs, or --patience. The default
ranking threshold is 4.0; use --positive-threshold to change it consistently
across models. --data-dir can override the standard dataset directory.

NCF and ItemKNN predict explicit ratings. ItemKNN tuning covers neighbor count,
similarity shrinkage, and minimum co-rating count. BPR treats ratings at or
above the threshold as positive feedback and samples negatives from items the
user never rated; its tuning metric is validation NDCG@10.

Training protocol
-----------------

NCF training uses binary labels: ratings >= 4 are positive and sampled unseen
items are negative, at a 1:4 positive-negative ratio. NCF uses
BCEWithLogitsLoss and tuning/early stopping are based on validation NDCG@10.
Test MAE/RMSE are reported using a linear calibration of NCF logits fitted on
train + validation explicit ratings.

BPR training and validation sampling include only train and validation
interactions when building the seen-item set. Test interactions are excluded
from both negative sampling and seen-item construction during training.

ItemKNN similarity is cosine similarity over a binary item co-occurrence
matrix: an item pair's similarity is based on whether users interacted with
both items, rather than on the 1-5 rating values. Explicit rating values remain
available for its MAE/RMSE prediction fallback.
