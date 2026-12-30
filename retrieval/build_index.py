"""
build_index.py — Phase 3 (Baseline): chunks -> embeddings saved to disk (indexing).

Computes the embedding of EVERY chunk (laws + RMF) once and saves:
    data/processed/index/embeddings.npy   matrix: one row per chunk, one column per number
    data/processed/index/chunks.jsonl     the chunks, in the SAME order as the rows
    data/processed/index/index_info.json  how the index was made (model, size, tokens, cost)

Row i of embeddings.npy is the vector of line i of chunks.jsonl: the order
is the only link between them, so both files are always written together.

Models (--model):
    small (default): text-embedding-3-small, 1,536 dims -> data/processed/index/
                     The baseline.
    large:           text-embedding-3-large, 3,072 dims -> data/processed/index_large/
                     Adopted in Phase 4: the index the API and the deploy use
                     (search.ADOPTED_EMBEDDING).
Text embedded: only the chunk's text (no headings).

The script refuses to overwrite an existing index: rebuilding the small one by
accident would silently change the index the eval measured and the API serves.

Usage (from the project root, after running the ingestion scripts):
    uv run python retrieval/build_index.py --model large
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

# search.py is in this same folder; it owns where each index lives.
from search import INDEX_DIRS


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHUNK_PATHS = [
    Path("data/processed/chunks_laws.jsonl"),
    Path("data/processed/chunks_rmf.jsonl"),
]
# One entry per embedding model: which OpenAI model, its price and where its
# index is saved. USD per 1M input tokens, from OpenAI's model pages
# (small checked 2026-12-17, large checked 2026-12-29).
MODELS = {
    "small": {
        "name": "text-embedding-3-small",
        "price_per_million_tokens": 0.02,
        "index_dir": INDEX_DIRS["small"],
    },
    "large": {
        "name": "text-embedding-3-large",
        "price_per_million_tokens": 0.13,
        "index_dir": INDEX_DIRS["large"],
    },
}

# Every index must hold the SAME chunks in the SAME order as the baseline
# index, or the comparison between models would not be fair.
BASELINE_CHUNKS_PATH = MODELS["small"]["index_dir"] / "chunks.jsonl"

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


def embed_texts(client, model_name, texts):
    """
    Asks the API for the embeddings of several texts, in batches.

    Input:
        client (openai.OpenAI): API client (reads OPENAI_API_KEY).
        model_name (str): e.g. "text-embedding-3-small".
        texts (list[str]): the texts to embed.
    Output:
        tuple:
            vectors (list[list[float]]): one vector per text, same order.
            model_used (str): exact model version the API reports.
            total_tokens (int): tokens charged, to compute the cost.
    Example:
        >>> vectors, model_used, tokens = embed_texts(client, "text-embedding-3-small", ["sueldo", "salario"])
        >>> len(vectors), len(vectors[0])
        (2, 1536)
    """
    vectors = []
    model_used = None
    total_tokens = 0

    # range(0, 1860, 100) -> 0, 100, 200, ... : the start of each batch.
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        response = client.embeddings.create(model=model_name, input=batch)

        # response.data has one item per text, in the same order as `batch`.
        for item in response.data:
            vectors.append(item.embedding)

        model_used = response.model
        total_tokens += response.usage.prompt_tokens
        print(f"  embedded {start + len(batch)}/{len(texts)}")

    return vectors, model_used, total_tokens


def check_same_chunks(chunks, baseline_path):
    """
    Fails if the chunks differ from the baseline index (ids or order).

    Input:
        chunks (list[dict]): the chunks about to be embedded.
        baseline_path (Path): chunks.jsonl of the baseline (small) index.
    Output:
        None. Raises ValueError if the chunk ids or their order differ.
    Example:
        >>> check_same_chunks(load_chunks(CHUNK_PATHS), BASELINE_CHUNKS_PATH)   # no error
    """
    baseline_ids = [chunk["chunk_id"] for chunk in load_chunks([baseline_path])]
    new_ids = [chunk["chunk_id"] for chunk in chunks]
    if new_ids != baseline_ids:
        raise ValueError(f"Chunks differ from {baseline_path}: the models would not be "
                         "compared on the same corpus. Re-run the ingestion or check the files.")


def main():
    """
    Builds one index: embeds every chunk and saves vectors + chunks + info.

    Input: --model small|large on the command line.
    Output: none (writes the three files in the model's index folder).
    """
    # argparse reads options from the command line: --model large.
    parser = argparse.ArgumentParser(description="Embed every chunk and save the index.")
    parser.add_argument("--model", choices=list(MODELS), default="small")
    model = MODELS[parser.parse_args().model]

    index_dir = model["index_dir"]
    embeddings_path = index_dir / "embeddings.npy"
    chunks_path = index_dir / "chunks.jsonl"
    info_path = index_dir / "index_info.json"

    # Never overwrite an index by accident (see the module docstring).
    if embeddings_path.exists():
        raise FileExistsError(f"{embeddings_path} already exists. Delete it on purpose to rebuild.")

    chunks = load_chunks(CHUNK_PATHS)
    if BASELINE_CHUNKS_PATH.exists():
        check_same_chunks(chunks, BASELINE_CHUNKS_PATH)
    texts = [chunk["text"] for chunk in chunks]
    print(f"Embedding {len(chunks)} chunks with {model['name']}...")

    # load_dotenv() copies .env into the environment so OpenAI() finds
    # OPENAI_API_KEY without the key being written in the code.
    load_dotenv()
    client = OpenAI()
    vectors, model_used, total_tokens = embed_texts(client, model["name"], texts)

    # float32 uses half the memory of the default float64 and is precise
    # enough for similarity (the API itself returns ~7 significant digits).
    matrix = np.array(vectors, dtype=np.float32)

    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, matrix)
    with open(chunks_path, "w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    cost = total_tokens * model["price_per_million_tokens"] / 1_000_000
    info = {
        "model_requested": model["name"],
        "model_used": model_used,
        "number_of_chunks": matrix.shape[0],      # rows
        "dimensions": matrix.shape[1],            # columns (numbers per vector)
        "total_tokens": total_tokens,
        "cost_usd": round(cost, 4),
        "embedded_text": "chunk text only (no headings)",
        "created": date.today().isoformat(),
    }
    with open(info_path, "w", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=2)

    print(f"\nMatrix shape: {matrix.shape} ({matrix.nbytes / 1_000_000:.1f} MB)")
    print(f"Tokens: {total_tokens}. Cost: ${cost:.4f}")
    print(f"Saved -> {index_dir}")


if __name__ == "__main__":
    main()
