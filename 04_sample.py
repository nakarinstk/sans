import multiprocessing

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import CODES_DIR, OUTPUT_DIR, SEED, make_parser
from sans import SemanticTree, UserSampler, sparsity_adaptive_depth


def load_codes(dataset, depth):
    own_codes = OUTPUT_DIR / dataset / f"codes_l{depth}.npy"
    if own_codes.exists():
        print(f"Using your own codes: {own_codes}")
        return np.load(own_codes)

    included_codes = CODES_DIR / f"{dataset}.csv.gz"
    print(f"Using the included codes: {included_codes}")
    asins = pd.read_csv(OUTPUT_DIR / dataset / "items.csv", dtype=str, keep_default_na=False)["asin"]
    codes = asins.map(pd.read_csv(included_codes, dtype=str, index_col="asin")[f"l{depth}"])
    return np.array([code.split("-") for code in codes], dtype=np.int64)


_tree = None


def _init_worker(codes):
    global _tree
    _tree = SemanticTree(codes)


def _sample_user(task):
    user, history, sad = task
    sampler = UserSampler(_tree, history, sad, np.random.default_rng([SEED, user]))
    return [sampler.sample(positive) for positive in history]


def sample_negatives(train, codes, n_jobs):
    train = train.sort_values(["user", "item"]).reset_index(drop=True)
    histories = train.groupby("user")["item"].agg(list)
    sad = sparsity_adaptive_depth(histories.str.len(), tree_depth=codes.shape[1])
    tasks = zip(histories.index, histories, sad)
    with multiprocessing.Pool(n_jobs, initializer=_init_worker, initargs=(codes,)) as pool:
        results = pool.imap(_sample_user, tasks, chunksize=64)
        negatives = [item for items in tqdm(results, total=len(histories), desc="SANS", unit=" users")
                     for item in items]
    return train.assign(negative_item=negatives)


def main():
    parser = make_parser("Sample one fixed SANS negative for every training interaction.", depth=True)
    parser.add_argument("--jobs", type=int, default=4, help="worker processes (default: 4)")
    args = parser.parse_args()
    output = OUTPUT_DIR / args.dataset

    train = pd.read_csv(output / "train.csv")
    triplets = sample_negatives(train, load_codes(args.dataset, args.depth), args.jobs)

    path = output / f"negatives_l{args.depth}.csv"
    triplets.to_csv(path, index=False)
    print(f"Saved {len(triplets):,} triplets to {path}")


if __name__ == "__main__":
    main()
