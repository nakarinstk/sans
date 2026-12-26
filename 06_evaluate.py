import numpy as np
import pandas as pd
import torch

from config import (LATENT_DIM, MRR_CUTOFF, N_LAYERS, OUTPUT_DIR, SPARSE_THRESHOLD, TOP_K, make_parser)
from models import build_graph, build_model

USERS_PER_BATCH = 256


@torch.no_grad()
def rank_test_items(user_emb, item_emb, seen, test):
    ranks = np.full(len(test), -1)
    seen_items = seen.groupby("user")["item"].agg(list)
    test_rows = test.groupby("user").indices
    test_items = test["item"].to_numpy()
    users = list(test_rows)
    for start in range(0, len(users), USERS_PER_BATCH):
        batch = users[start:start + USERS_PER_BATCH]
        scores = user_emb[batch] @ item_emb.T
        for row, user in enumerate(batch):
            scores[row, seen_items[user]] = float("-inf")
        top = scores.topk(max(TOP_K, MRR_CUTOFF), dim=1).indices.cpu().numpy()
        for row, user in enumerate(batch):
            position = {item: rank for rank, item in enumerate(top[row].tolist())}
            for i in test_rows[user]:
                ranks[i] = position.get(int(test_items[i]), -1)
    return ranks


def user_metrics(ranks, users):
    found = ranks.clip(0)
    in_top_k = (ranks >= 0) & (ranks < TOP_K)
    in_mrr_cutoff = (ranks >= 0) & (ranks < MRR_CUTOFF)
    metrics = pd.DataFrame({
        f"NDCG@{TOP_K}": np.where(in_top_k, 1 / np.log2(found + 2), 0.0),
        f"HR@{TOP_K}": in_top_k.astype(float),
        "MRR": np.where(in_mrr_cutoff, 1 / (found + 1), 0.0),
    })
    return 100 * metrics.groupby(np.asarray(users)).mean().rename_axis("user")


def main():
    args = make_parser(
        "Rank all items for every test user and report NDCG@20, HR@20 and MRR in percent.",
        depth=True, device=True, model=True,
    ).parse_args()
    output = OUTPUT_DIR / args.dataset
    name = f"{args.model}_l{args.depth}"

    train, val, test = (pd.read_csv(output / f"{split}.csv")[["user", "item"]] for split in ("train", "val", "test"))
    n_users, n_items = len(pd.read_csv(output / "users.csv")), len(pd.read_csv(output / "items.csv"))
    model = build_model(args.model, n_users, n_items, LATENT_DIM, N_LAYERS).to(args.device)
    model.load_state_dict(torch.load(output / f"{name}.pt", map_location=args.device))
    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model(build_graph(train, n_users, n_items).to(args.device))

    ranks = rank_test_items(user_emb, item_emb, pd.concat([train, val]), test)
    metrics = user_metrics(ranks, test["user"])
    n_train = train["user"].value_counts().reindex(metrics.index)
    metrics.assign(n_train=n_train).to_csv(output / f"{name}_metrics.csv")
    print(f"{args.dataset} {name}")
    print(pd.DataFrame({"All": metrics.mean(), "Sparse": metrics[n_train < SPARSE_THRESHOLD].mean()})
          .round(4).to_string())


if __name__ == "__main__":
    main()
