"""Print yearly user, item, and interaction counts for Amazon Reviews."""
'''(.venv) PS E:\ADMIN\src\amazon-yelp-precook> python data/amazon_yearly_statistics.py
[Amazon] Đang tải: raw_review_Books (split=full)...
`trust_remote_code` is not supported anymore.
Please check that the Hugging Face dataset 'McAuley-Lab/Amazon-Reviews-2023' isn't based on a loading script and remove `trust_remote_code`.
If the dataset is based on a loading script, please ask the dataset author to remove it and convert it to a standard format like Parquet.
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Using the latest cached version of the dataset since McAuley-Lab/Amazon-Reviews-2023 couldn't be found on the Hugging Face Hub
Found the latest cached dataset configuration 'raw_review_Books' at C:\Users\ADMIN\.cache\huggingface\datasets\McAuley-Lab___amazon-reviews-2023\raw_review_Books\0.0.0\16b76e0823d73bb8cff1e9c5e3e37dbc46ae3daee380417ae141f5e67d3ea8e8 (last modified on Sun Nov 29 13:47:37 2026).
Loading dataset shards: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████| 33/33 [00:12<00:00,  2.65it/s]
[Amazon] Đã tải 29,475,453 bản ghi. Các cột: ['user_id', 'parent_asin', 'rating', 'timestamp']
  - Sau khi bỏ missing: 29,475,453 / 29,475,453
  - Sau khi bỏ trùng lặp tuyệt đối: 29,142,321 (đã bỏ 333,132)
  - Sau khi khử trùng (user_id, item_id) giữ timestamp mới nhất: 29,139,329
After 5-core filtering: 9,488,297 interactions, 776,370 users, 495,063 items
 year   users   items interactions
 1996       3      12           12
 1997     486     849        1,016
 1998   2,053   3,690        5,309
 1999   4,581   6,579       11,024
 2000  11,272  18,989       49,426
 2001  13,002  21,381       53,899
 2002  14,152  22,692       55,338
 2003  14,963  23,498       55,196
 2004  17,801  26,240       63,147
 2005  24,918  33,633       84,588
 2006  30,677  39,487       95,536
 2007  41,268  47,715      119,869
 2008  46,891  53,326      137,069
 2009  56,299  61,390      172,008
 2010  70,204  72,755      211,688
 2011  85,485  86,063      267,602
 2012 121,373 112,226      362,440
 2013 222,777 175,048      703,544
 2014 284,161 210,910      959,582
 2015 317,756 229,026    1,079,697
 2016 320,823 218,892    1,045,447
 2017 286,660 199,940      863,580
 2018 247,323 183,204      765,881
 2019 226,896 163,599      692,164
 2020 188,564 125,497      536,647
 2021 170,353 122,238      522,637
 2022 140,057 106,536      443,350
 2023  54,723  44,442      130,601'''
import argparse
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.preprocess import (  # noqa: E402
    apply_k_core,
    clean_and_deduplicate,
    load_amazon_reviews_hf,
    normalize_amazon_schema,
)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def summarize_by_year(interactions: pd.DataFrame) -> pd.DataFrame:
    """Count distinct users/items and interactions for each review year."""
    years = pd.to_datetime(
        interactions["timestamp"], unit="ms", errors="coerce", utc=True
    ).dt.year
    dated = interactions.assign(year=years).dropna(subset=["year"])
    summary = (
        dated.groupby("year")
        .agg(
            users=("user_id", "nunique"),
            items=("item_id", "nunique"),
            interactions=("user_id", "size"),
        )
        .reset_index()
    )
    summary["year"] = summary["year"].astype("int64")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Report yearly user, item, and interaction counts for an Amazon "
            "Reviews 2023 category after iterative k-core filtering."
        )
    )
    parser.add_argument("--amazon-category", default="Books")
    parser.add_argument(
        "--min-interactions",
        type=positive_int,
        default=5,
        help="Minimum interactions required for every user and item (default: 5).",
    )
    parser.add_argument(
        "--max-records",
        type=positive_int,
        help="Optionally limit downloaded records for a quick smoke test.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optionally save the yearly table as a CSV file.",
    )
    args = parser.parse_args()

    raw = load_amazon_reviews_hf(
        category=args.amazon_category,
        max_records=args.max_records,
        include_review_text=False,
    )
    clean = clean_and_deduplicate(normalize_amazon_schema(raw))
    filtered = apply_k_core(clean, k=args.min_interactions)
    print(
        f"After {args.min_interactions}-core filtering: "
        f"{len(filtered):,} interactions, "
        f"{filtered['user_id'].nunique():,} users, "
        f"{filtered['item_id'].nunique():,} items"
    )

    summary = summarize_by_year(filtered)
    if summary.empty:
        print("No interactions with a valid timestamp to report.")
    else:
        print(
            summary.to_string(
                index=False,
                formatters={
                    "users": "{:,}".format,
                    "items": "{:,}".format,
                    "interactions": "{:,}".format,
                },
            )
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.output, index=False)
        print(f"Saved yearly statistics to {args.output}")


if __name__ == "__main__":
    main()
