import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import DATA_DIR, MIN_INTERACTIONS, OUTPUT_DIR, SEED, make_parser


def load_item_text(path, wanted):
    text = {}
    with open(path, encoding="utf-8") as lines:
        for line in tqdm(lines, desc="Reading metadata", unit=" items"):
            record = json.loads(line)
            if record["parent_asin"] in wanted:
                title = record["title"] or ""
                description = record["description"][0] if record["description"] else ""
                sentence = f"{title} {description}".strip()
                if sentence:
                    text[record["parent_asin"]] = sentence
    return text


def k_core(ratings, k):
    while True:
        user_count = ratings.groupby("user_id")["asin"].transform("size")
        item_count = ratings.groupby("asin")["user_id"].transform("size")
        keep = (user_count >= k) & (item_count >= k)
        if keep.all():
            return ratings
        ratings = ratings[keep]


def split_by_time(ratings):
    ratings = ratings.sort_values("timestamp", kind="stable").drop_duplicates(["user", "item"])
    position = ratings.groupby("user").cumcount()
    n = ratings.groupby("user")["item"].transform("size")
    n_held_out = (n * 0.10).round()
    is_test = position >= n - n_held_out
    is_val = (position >= n - 2 * n_held_out) & ~is_test
    return [
        ratings.loc[rows, ["user", "item"]].sort_values(["user", "item"]).reset_index(drop=True)
        for rows in (~is_val & ~is_test, is_val, is_test)
    ]


def add_validation_negatives(train, val, n_items):
    seen = pd.concat([train, val]).groupby("user")["item"].agg(set)
    rng = np.random.default_rng(SEED)
    negatives = []
    for user in val["user"]:
        negative = int(rng.integers(n_items))
        while negative in seen[user]:
            negative = int(rng.integers(n_items))
        negatives.append(negative)
    return val.assign(negative_item=negatives)


def main():
    args = make_parser("Filter the raw ratings, split them by time, and build the item text.").parse_args()
    data, output = DATA_DIR / args.dataset, OUTPUT_DIR / args.dataset
    output.mkdir(parents=True, exist_ok=True)

    ratings = pd.read_csv(data / f"{args.dataset}.csv", dtype={"user_id": str, "parent_asin": str})
    ratings = ratings.rename(columns={"parent_asin": "asin"})
    text = load_item_text(data / f"meta_{args.dataset}.jsonl", set(ratings["asin"]))
    ratings = k_core(ratings[ratings["asin"].isin(text)], MIN_INTERACTIONS)

    ratings["user"], user_ids = pd.factorize(ratings["user_id"], sort=True)
    ratings["item"], asins = pd.factorize(ratings["asin"], sort=True)
    train, val, test = split_by_time(ratings)
    val = add_validation_negatives(train, val, len(asins))

    pd.DataFrame({"user": range(len(user_ids)), "user_id": user_ids}).to_csv(output / "users.csv", index=False)
    pd.DataFrame({"item": range(len(asins)), "asin": asins, "text": [text[a] for a in asins]}).to_csv(
        output / "items.csv", index=False)
    for name, split in (("train", train), ("val", val), ("test", test)):
        split.to_csv(output / f"{name}.csv", index=False)
    print(f"{len(user_ids):,} users, {len(asins):,} items, "
          f"{len(train):,} train / {len(val):,} val / {len(test):,} test interactions")


if __name__ == "__main__":
    main()
