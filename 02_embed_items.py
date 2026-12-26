import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import ENCODER, MAX_TOKENS, OUTPUT_DIR, make_parser

CHUNK_SIZE = 512


def main():
    parser = make_parser("Optional: encode each item's text with Qwen3-Embedding-4B.", device=True)
    parser.add_argument("--batch-size", type=int, default=8, help="lower this if the GPU runs out of memory")
    args = parser.parse_args()
    output = OUTPUT_DIR / args.dataset

    texts = pd.read_csv(output / "items.csv", dtype=str, keep_default_na=False)["text"].tolist()
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    encoder = SentenceTransformer(ENCODER, device=args.device, model_kwargs={"torch_dtype": dtype})
    encoder.tokenizer.padding_side = "left"
    encoder.max_seq_length = MAX_TOKENS

    chunks = []
    for start in tqdm(range(0, len(texts), CHUNK_SIZE), desc="Encoding items"):
        chunks.append(encoder.encode(texts[start:start + CHUNK_SIZE], batch_size=args.batch_size,
                                     prompt="", normalize_embeddings=True, show_progress_bar=False))
    embeddings = np.concatenate(chunks).astype(np.float32)
    np.save(output / "embeddings.npy", embeddings)
    print(f"Saved embeddings with shape {embeddings.shape}")


if __name__ == "__main__":
    main()
