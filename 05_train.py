import pandas as pd
import torch
from torch.nn import functional as F
from tqdm import tqdm

from config import (BATCH_SIZE, LATENT_DIM, LEARNING_RATE, MAX_EPOCHS, N_LAYERS, OUTPUT_DIR,
                    PATIENCE, SEED, make_parser)
from models import build_graph, build_model

MIN_IMPROVEMENT = 1e-4


def load_triplets(path, device):
    return torch.as_tensor(pd.read_csv(path)[["user", "item", "negative_item"]].to_numpy(), device=device)


def bpr_loss(model, graph, batch):
    users, items = model(graph)
    user, positive, negative = users[batch[:, 0]], items[batch[:, 1]], items[batch[:, 2]]
    return -F.logsigmoid((user * positive).sum(-1) - (user * negative).sum(-1)).mean()


def main():
    parser = make_parser(
        "Train LightGCN or MF with BPR loss on the SANS negatives.",
        depth=True, device=True, model=True,
    )
    parser.add_argument("--weight-decay", type=float, required=True)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    output = OUTPUT_DIR / args.dataset
    checkpoint = output / f"{args.model}_l{args.depth}.pt"

    n_users, n_items = len(pd.read_csv(output / "users.csv")), len(pd.read_csv(output / "items.csv"))
    train = load_triplets(output / f"negatives_l{args.depth}.csv", args.device)
    val = load_triplets(output / "val.csv", args.device)
    graph = build_graph(pd.read_csv(output / "train.csv"), n_users, n_items).to(args.device)
    model = build_model(args.model, n_users, n_items, LATENT_DIM, N_LAYERS).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=args.weight_decay)

    best_loss, bad_epochs = float("inf"), 0
    progress = tqdm(range(args.epochs), desc=checkpoint.stem)
    for _ in progress:
        model.train()
        train_loss = 0.0
        for rows in torch.randperm(len(train), device=args.device).split(BATCH_SIZE):
            loss = bpr_loss(model, graph, train[rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(rows) / len(train)

        model.eval()
        with torch.no_grad():
            val_loss = sum(bpr_loss(model, graph, batch).item() * len(batch) / len(val)
                           for batch in val.split(BATCH_SIZE))
        progress.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}")

        if val_loss < best_loss - MIN_IMPROVEMENT:
            best_loss, bad_epochs = val_loss, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    print(f"Best validation loss {best_loss:.4f}, saved to {checkpoint}")


if __name__ == "__main__":
    main()
