"""
build_index.py — Phase 3 (Baseline): chunks -> embeddings saved to disk (indexing).

Computes the embedding of EVERY chunk (laws + RMF) once and saves:
    data/processed/index/embeddings.npy   matrix: one row per chunk, one column per number
    data/processed/index/chunks.jsonl     the chunks, in the SAME order as the rows
    data/processed/index/index_info.json  how the index was made (model, size, tokens, cost)

Row i of embeddings.npy is the vector of line i of chunks.jsonl: the order
is the only link between them, so both files are always written together.

Baseline decisions:
    - Model: text-embedding-3-small (OpenAI). "large" is a Phase 4 experiment.
    - Text embedded: only the chunk's text (no headings). Headings are a
      Phase 4 experiment.

Usage (from the project root, after running the ingestion scripts):
    uv run python retrieval/build_index.py
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHUNK_PATHS = [
    Path("data/processed/chunks_laws.jsonl"),
    Path("data/processed/chunks_rmf.jsonl"),
]
INDEX_DIR = Path("data/processed/index")
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"
INDEX_CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
INDEX_INFO_PATH = INDEX_DIR / "index_info.json"

EMBEDDING_MODEL = "text-embedding-3-small"
# USD per 1M input tokens, from OpenAI's model page (checked 2026-12-17).
PRICE_PER_MILLION_TOKENS = 0.02

# How many chunks are sent in ONE API call. The API accepts many texts per
# call, but limits the total tokens per call; 100 chunks (~60k tokens) is
# far below that limit and still needs only 19 calls for 1,860 chunks.
BATCH_SIZE = 100


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_chunks(paths):
    """
    Reads and joins the chunks of several JSONL files, keeping their order.

    Input:
        paths (list[Path]): chunk files (laws, RMF).
    Output:
        list[dict]: all chunks, laws first, then RMF.
    Example:
        >>> len(load_chunks(CHUNK_PATHS))
        1860
    """
    chunks = []
    for path in paths:
        with open(path, encoding="utf-8") as file:
            for raw_record in file:
                chunks.append(json.loads(raw_record))
    return chunks


def embed_texts(client, texts):
    """
    Asks the API for the embeddings of several texts, in batches.

    Input:
        client (openai.OpenAI): API client (reads OPENAI_API_KEY).
        texts (list[str]): the texts to embed.
    Output:
        tuple:
            vectors (list[list[float]]): one vector per text, same order.
            model_used (str): exact model version the API reports.
            total_tokens (int): tokens charged, to compute the cost.
    Example:
        >>> vectors, model_used, tokens = embed_texts(client, ["sueldo", "salario"])
        >>> len(vectors), len(vectors[0])
        (2, 1536)
    """
    vectors = []
    model_used = None
    total_tokens = 0

    # range(0, 1860, 100) -> 0, 100, 200, ... : the start of each batch.
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)

        # response.data has one item per text, in the same order as `batch`.
        for item in response.data:
            vectors.append(item.embedding)

        model_used = response.model
        total_tokens += response.usage.prompt_tokens
        print(f"  embedded {start + len(batch)}/{len(texts)}")

    return vectors, model_used, total_tokens


def main():
    """
    Builds the index: embeds every chunk and saves vectors + chunks + info.

    Input: none (uses the configuration above).
    Output: none (writes the three files in INDEX_DIR).
    """
    chunks = load_chunks(CHUNK_PATHS)
    texts = [chunk["text"] for chunk in chunks]
    print(f"Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...")

    # load_dotenv() copies .env into the environment so OpenAI() finds
    # OPENAI_API_KEY without the key being written in the code.
    load_dotenv()
    client = OpenAI()
    vectors, model_used, total_tokens = embed_texts(client, texts)

    # float32 uses half the memory of the default float64 and is precise
    # enough for similarity (the API itself returns ~7 significant digits).
    matrix = np.array(vectors, dtype=np.float32)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, matrix)
    with open(INDEX_CHUNKS_PATH, "w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    cost = total_tokens * PRICE_PER_MILLION_TOKENS / 1_000_000
    info = {
        "model_requested": EMBEDDING_MODEL,
        "model_used": model_used,
        "number_of_chunks": matrix.shape[0],      # rows
        "dimensions": matrix.shape[1],            # columns (numbers per vector)
        "total_tokens": total_tokens,
        "cost_usd": round(cost, 4),
        "embedded_text": "chunk text only (no headings)",
        "created": date.today().isoformat(),
    }
    with open(INDEX_INFO_PATH, "w", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=2)

    print(f"\nMatrix shape: {matrix.shape} ({matrix.nbytes / 1_000_000:.1f} MB)")
    print(f"Tokens: {total_tokens}. Cost: ${cost:.4f}")
    print(f"Saved -> {INDEX_DIR}")


if __name__ == "__main__":
    main()
