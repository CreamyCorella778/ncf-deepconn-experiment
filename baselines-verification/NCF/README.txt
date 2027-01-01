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
For MovieLens, each user's latest timestamp is the test interaction, the
second-latest is validation, and all earlier interactions are training data.

The comparison command runs all three models with the same data splits, seed,
test positives, and saved negative candidates. For each eligible test user it
chooses one random held-out rating >= the configured positive threshold, then
ranks that item against the same 100 randomly sampled items the user never
rated (101 candidates total).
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
runs. To tune more quickly, lower --trials, --epochs, --pretrain-epochs, or
--patience. A quick smoke run can use --trials 2 --epochs 15
--pretrain-epochs 2 --patience 2. The default positive threshold is 1.0 for
MovieLens (all observed ratings are positive) and 4.0 for Amazon/Yelp. Use
--positive-threshold to override it consistently across models. --data-dir can
override the standard dataset directory.

NCF and ItemKNN predict explicit ratings. ItemKNN tuning covers neighbor count,
similarity shrinkage, and minimum co-rating count. BPR treats ratings at or
above the threshold as positive feedback and samples negatives from items the
user never rated; its tuning metric is validation NDCG@10.

Training protocol
-----------------

NCF training uses binary labels: ratings >= the configured positive threshold
are positive and sampled unseen items are negative, at a 1:4 positive-negative
ratio. Four fresh negatives per positive are sampled again each epoch. During
tuning, GMF and MLP are pretrained separately with Adam for up to 10 epochs by
default (`--pretrain-epochs`); each branch uses validation NDCG@10 for early
stopping with the configured `--patience`. Each branch's best checkpoint and
epoch count are kept independently. Their weights initialize NeuMF with
alpha=0.5, which is fine-tuned with vanilla SGD. Final pretraining uses those
selected epoch counts on train + validation without reusing validation for
early stopping. NCF uses BCEWithLogitsLoss and NeuMF tuning/early stopping are
also based on validation NDCG@10. Its search tests SGD learning rates 0.01/0.05,
batch sizes 1024/2048, dropout 0.0, and low/zero weight decay; GMF and MLP
dimensions are matched at predictive-factor sizes 32/64.
Test MAE/RMSE are reported using a linear calibration of NCF logits fitted on
train + validation explicit ratings.

BPR and NCF allow up to 40 epochs by default, with early stopping controlled
by validation NDCG@10 and the configured patience. Override --epochs if a longer
training budget is desired.

BPR training and validation sampling include only train and validation
interactions when building the seen-item set. Test interactions are excluded
from both negative sampling and seen-item construction during training.
All three models use the same validation positive and negative candidate file;
validation negative generation uses only train + validation interactions.

ItemKNN similarity and ranking scores use cosine similarity over a binary
item co-occurrence matrix of positive interactions (ratings at or above the
configured threshold), rather than the 1-5 rating values. Explicit rating
values remain available for its MAE/RMSE predictions.
