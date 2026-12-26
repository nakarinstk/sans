# SANS: Sparsity-Aware Negative Sampling via Hierarchical Item Semantics

SANS picks the negative items used to train a recommender. It builds a tree of items from their text, then:

1. **adapts hardness to user sparsity:** users with few interactions get negatives far from the positive item in the tree, and users with many interactions get closer ones;
2. **filters by semantic history:** it skips the branches a user has already visited, because their unseen items are the most likely false negatives.

SANS does not use the recommender's predictions, so it works with different recommenders. This repository contains SANS and the training and evaluation of LightGCN and matrix factorization (MF) on its negatives.

## Setup

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

Then download the data by following [DATA.md](DATA.md).

## Run

Run these commands from this folder. Each step reads the output of the previous ones from `outputs/<dataset>/`.

```bash
DATASET=Grocery_and_Gourmet_Food    # or Books, Beauty_and_Personal_Care

python 01_preprocess.py --dataset $DATASET
python 04_sample.py     --dataset $DATASET --depth 3
python 05_train.py      --dataset $DATASET --depth 3 --model lightgcn --weight-decay 1e-6
python 06_evaluate.py   --dataset $DATASET --depth 3 --model lightgcn
```

This uses the semantic codes included in [codes/](codes/), so you can skip steps 02 and 03.

### Options

- `--depth` (required) is the number of tree levels L: 3, 5 or 7.
- `--weight-decay` is the L2 regularization of the optimizer.
- `--model` is `lightgcn` or `mf`.
- `--device cuda:1` selects a GPU for steps 02, 03, 05 and 06.
- `--jobs` sets the number of processes of step 04.

All other settings are in [config.py](config.py), except the RQ-VAE settings, which are at the top of [03_semantic_codes.py](03_semantic_codes.py).

### Optional: train your own semantic codes

Run these two steps after `01_preprocess.py` and before `04_sample.py`:

```bash
python 02_embed_items.py    --dataset $DATASET              # encode item text with Qwen3-Embedding-4B
python 03_semantic_codes.py --dataset $DATASET --depth 3    # train the RQ-VAE and export the codes
```

`04_sample.py` uses your own codes whenever `outputs/<dataset>/codes_l<depth>.npy` exists. Delete that file to go back to the included codes. If step 02 runs out of GPU memory, lower `--batch-size` (default 8).

## Evaluation

- All items are ranked for each user, except the user's training and validation items.
- Each test interaction is scored on its own. Scores are averaged within each user, then over users, and shown in percent.
- MRR counts a test item only if it is ranked in the top 100.
- Sparse users have fewer than 30 training interactions.

## Files

| File | Purpose |
|---|---|
| `01_preprocess.py` | 12-core filtering, 80/10/10 split by time for each user |
| `02_embed_items.py` | Optional: item text embeddings |
| `03_semantic_codes.py` | Optional: train the RQ-VAE and export semantic codes |
| `04_sample.py` | Sample one fixed SANS negative per training interaction |
| `05_train.py` | BPR training of LightGCN and MF |
| `06_evaluate.py` | Full-ranking NDCG@20, HR@20 and MRR |
| `config.py` | Paths and hyperparameters |
| `sans.py` | The SANS method, used by step 04 |
| `models.py` | LightGCN and MF, used by steps 05 and 06 |
| `rqvae.py` | The RQ-VAE model, used by step 03 |
| `codes/` | Ready-made semantic codes: product ID (`asin`) and its code at depths 3, 5 and 7 |
