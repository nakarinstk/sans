import copy

import numpy as np
import torch

from config import CODEBOOK_SIZES, OUTPUT_DIR, SEED, make_parser
from rqvae import RQVAE

BATCH_SIZE = 1024
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5
WARMUP_EPOCHS = 10
MAX_EPOCHS = 2000
PATIENCE = 30
VALIDATION_FRACTION = 0.05
KMEANS_ITERATIONS = 30
KMEANS_SAMPLES = 50_000
USAGE_SAMPLES = 20_000
MIN_PERPLEXITY_RATIO = 0.25
USAGE_WEIGHT = 0.05


def run_epoch(model, x, rows, optimizer=None, quantize=True):
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(rows), BATCH_SIZE):
            batch = x[rows[start:start + BATCH_SIZE]]
            reconstruction, commitment = model(batch, quantize)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                (reconstruction + commitment).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
            total += reconstruction.item() * len(batch)
    return total / len(rows)


def encode_all(model, x):
    model.eval()
    return torch.cat([model.encode(batch) for batch in x.split(BATCH_SIZE)]).cpu().numpy()


def usage_penalty(codes, sizes):
    shortfalls = []
    for column, size in zip(codes.T, sizes):
        p = np.bincount(column, minlength=size) / len(codes)
        p = p[p > 0]
        perplexity = np.exp(-(p * np.log(p)).sum())
        shortfalls.append(max(0.0, MIN_PERPLEXITY_RATIO - perplexity / size))
    return float(np.mean(shortfalls))


def train_rqvae(embeddings, sizes, device, max_epochs=MAX_EPOCHS):
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    x = torch.as_tensor(np.asarray(embeddings, dtype=np.float32), device=device)

    split_rng, order_rng, usage_rng = (np.random.default_rng(SEED + i) for i in range(3))
    order = split_rng.permutation(len(x))
    n_val = round(len(x) * VALIDATION_FRACTION)
    val_rows, train_rows = order[:n_val], order[n_val:]
    usage_rows = usage_rng.choice(train_rows, min(len(train_rows), USAGE_SAMPLES), replace=False)

    model = RQVAE(x.shape[1], sizes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    for epoch in range(1, WARMUP_EPOCHS + 1):
        loss = run_epoch(model, x, order_rng.permutation(train_rows), optimizer, quantize=False)
        print(f"warmup {epoch}: reconstruction {loss:.4f}", flush=True)
    sample = split_rng.choice(train_rows, min(len(train_rows), KMEANS_SAMPLES), replace=False)
    model.initialize_codebooks(x[sample], KMEANS_ITERATIONS, SEED, BATCH_SIZE)

    best_score, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(1, max_epochs + 1):
        run_epoch(model, x, order_rng.permutation(train_rows), optimizer)
        val_loss = run_epoch(model, x, val_rows)
        score = val_loss + USAGE_WEIGHT * usage_penalty(encode_all(model, x[usage_rows]), sizes)
        print(f"epoch {epoch}: validation reconstruction {val_loss:.4f}, selection score {score:.4f}", flush=True)
        if score < best_score:
            best_score, best_state, bad_epochs = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return encode_all(model, x)


def main():
    args = make_parser(
        "Optional: train an RQ-VAE on the item embeddings and export hierarchical semantic codes.",
        depth=True, device=True,
    ).parse_args()
    output = OUTPUT_DIR / args.dataset
    codes = train_rqvae(np.load(output / "embeddings.npy"), CODEBOOK_SIZES[args.depth], args.device)
    np.save(output / f"codes_l{args.depth}.npy", codes)
    print(f"Saved codes with shape {codes.shape}; {len(np.unique(codes, axis=0)):,} distinct codes")


if __name__ == "__main__":
    main()
