# NCF and DeepCoNN baseline

## Install

```powershell
python -m pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches the local CUDA setup
before installing the other requirements.

## Prepare data

The generated datasets and raw review files are intentionally excluded from
version control because they can be very large. Place the Yelp review JSONL
file at `data/raw/yelp_academic_dataset_review.json`, or let the Amazon
preprocessor download its source dataset.

```powershell
python data/preprocess.py --dataset yelp --yelp-start-year 2019 --yelp-end-year 2022
python data/preprocess.py --dataset amazon --amazon-category Books
```

Use `--max-records N` for a smaller preprocessing smoke test. Outputs are
written under `data/processed/yelp` or `data/processed/amazon`, including the
rating splits and review documents required by DeepCoNN.
Yelp preprocessing defaults to reviews dated from 2019 through 2022; use
`--yelp-start-year` and `--yelp-end-year` to select another inclusive range.
`--max-records` still limits the number of input lines read before date filtering.
Amazon preprocessing defaults to the Books category, loads the Amazon Reviews
2023 source, and keeps only verified reviews from 2022. It drops reviews without
text or ratings, removes
non-English reviews, URLs, HTML, and English stopwords, then drops reviews
whose text is empty after cleaning. Both datasets use iterative 5-core
filtering and a reproducible random 8:1:1 train/validation/test split (seed 42).
The rating and review-document output formats remain unchanged.

Before training and evaluating, precompute fixed test negatives from all three
interaction splits:

```powershell
python export_negatives.py --data-dir data/processed/amazon
```

The script writes 99 unseen item IDs per test user to
`data/processed/test_negatives.pkl` using seed 42. For Yelp, pass
`--data-dir data/processed/yelp`; this regenerates the same output file for
that dataset. If the shared file is absent, evaluation also checks for
`test_negatives.pkl` inside the selected dataset directory.

## Dataset statistics

After preparing both datasets, print their user/item/review counts, word
counts, average reviews per user, average words per review, and sparsity:

```powershell
python data/statistics.py
```

Use `--dataset amazon` or `--dataset yelp` to report one dataset. Word counts
are calculated from the cleaned, length-limited training review documents in
`user_reviews.pkl`; words per review is divided by the number of training
reviews. The other interaction statistics use all three rating splits.

To report yearly users, items, and interactions for Amazon Books after
iteratively retaining only users and items with at least five interactions:

```powershell
python data/amazon_yearly_statistics.py
```

The script loads the Amazon Reviews 2023 `raw_review_Books` data, removes
duplicate user-item reviews using the latest timestamp, and applies 5-core
filtering before counting entities and interactions by UTC review year. Use
`--output results/amazon_books_yearly.csv` to save the table as CSV, or
`--min-interactions N` to change the k-core threshold.

## Train and evaluate

Use the config for the model/dataset pair you want to run:

```powershell
python run_compare.py --config configs/ncf.yaml
python run_compare.py --config configs/ncf_yelp.yaml
python run_compare.py --config configs/deepconn_amazon.yaml
python run_compare.py --config configs/deepconn.yaml
```

The four configs cover NCF/Amazon, NCF/Yelp, DeepCoNN/Amazon, and DeepCoNN/Yelp.
`--dataset` can still override the dataset without editing a config.
Relative data paths are resolved from the repository root, and the runner
prints the selected dataset and absolute data directory before training.
DeepCoNN loads 300-dimensional GloVe vectors from
`data/embeddings/glove.6B.300d.txt` and caches the vocabulary matrix as
`glove_matrix_<vocab-size>x300.npy` beside the source file. Cache metadata
checks the vocabulary and GloVe source before reuse. Words without a matching
vector use seeded random initialization, and the padding vector remains zero.
The hybrid DeepCoNN also adds learned user and item ID embeddings to the
corresponding CNN text representations; GloVe and ID embeddings are fine-tuned
during training.
Training stops when validation RMSE fails to improve for three consecutive
epochs and restores the best validation checkpoint before test evaluation.

To log training and test metrics to Weights & Biases, set `wandb.enabled: true`
in the selected config and optionally change `wandb.project`. Authenticate with
`wandb login` or the `WANDB_API_KEY` environment variable before running.
Training loss and validation RMSE/MAE are logged each epoch; test RMSE, MAE,
HR@10, and NDCG@10 are written to the run summary.

To select and save ten random Amazon target items without loading a model:

```powershell
python predict_amazon_targets.py --sample-only --seed 42
```

The script saves the encoded item indices and original Amazon item IDs in
`results/amazon_target_items.json`. To predict with a trained DeepCoNN
checkpoint, run:

```powershell
python predict_amazon_targets.py --config configs/deepconn_amazon.yaml --checkpoint best_deepconn_amazon.pt
```

Predicted scores and the items' ranks among those ten targets for every indexed
user are written to `results/amazon_target_predictions.csv`. The target file is
reused on later runs so scores remain comparable; pass `--resample --seed 123`
to choose a new set. `--output`, `--target-items`, and `--batch-users` can
override the respective paths and inference batch size. Ranks are calculated
separately for each user across the ten selected items, with ties broken by
item index.

Start a W&B Sweep by selecting both the model and dataset from the command
line; no config file edits are needed:

```cmd
python run_sweep.py --model deepconn --dataset yelp --count 30
```

Use `--model ncf` to tune NCF, or choose `amazon` instead of `yelp`. The
optional `--project` and `--entity` arguments select the W&B destination.
Sweep runs minimize validation RMSE from the best epoch without evaluating the
held-out test set. After tuning, run the regular training command with the same
`--dataset` to evaluate the selected model on test. Ensure all rating splits
for that dataset are prepared before starting the sweep; the fixed test
negative pickle is only needed for final test evaluation.

To resume an existing sweep, pass its ID. If using a short sweep ID, also pass
the project (and entity, if applicable):

```cmd
python run_sweep.py --model deepconn --dataset yelp --sweep_id abc123 --project ncf-deepconn-experiment
```

Pass both config paths with repeated `--config` options to run and compare
both models. Test output includes RMSE, MAE, HR@10, and NDCG@10. Ranking
metrics use one held-out positive and the 99 fixed items in
`data/processed/test_negatives.pkl`; these items are not rated by the user in
any split. The fixed K and sample count are in each config. The test split is
evaluated only after model selection on validation RMSE.

For a paired multi-seed experiment, use a separate runner with one config per
model and the same dataset/splits:

```powershell
python run_multiseed.py --config configs/ncf_amazon.yaml --config configs/deepconn_amazon.yaml
```

By default this runs seeds `42, 100, 2024`. Use `--seeds` to
override them and `--negative-seed` to select the fixed ranking-negative
sample. The same test rows and generated negative items are reused for both
models and every training seed. The current NCF/DeepCoNN rating-regression
training pipeline does not sample training negatives; sampled negatives are
used for ranking evaluation only. Each run writes per-example rating
predictions and per-candidate ranking scores under
`results/multi_seed/<model>/seed_<seed>/`. The output directory also contains
the fixed negatives, metrics for every seed, and `summary.csv` with the
cross-seed mean and sample standard deviation for RMSE, MAE, HR@K, and NDCG@K.
