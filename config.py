import argparse
from pathlib import Path

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
CODES_DIR = Path(__file__).parent / "codes"

DATASETS = ["Beauty_and_Personal_Care", "Books", "Grocery_and_Gourmet_Food"]
SEED = 42

MIN_INTERACTIONS = 12

ENCODER = "Qwen/Qwen3-Embedding-4B"
MAX_TOKENS = 512

CODEBOOK_SIZES = {
    3: [32, 36, 36],
    5: [8, 8, 8, 9, 9],
    7: [4, 4, 4, 5, 5, 5, 5],
}

LATENT_DIM = 64
N_LAYERS = 2
BATCH_SIZE = 2048
LEARNING_RATE = 1e-3
MAX_EPOCHS = 1000
PATIENCE = 20

TOP_K = 20
MRR_CUTOFF = 100
SPARSE_THRESHOLD = 30


def make_parser(description, depth=False, device=False, model=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    if depth:
        parser.add_argument("--depth", type=int, required=True, choices=sorted(CODEBOOK_SIZES),
                            help="number of tree levels L")
    if device:
        parser.add_argument("--device", default="cuda", help='e.g. "cuda:0" or "cpu" (default: cuda)')
    if model:
        parser.add_argument("--model", default="lightgcn", choices=["lightgcn", "mf"])
    return parser
