"""
search.py — Phase 3 (Baseline): question -> the k most similar chunks (retrieval).

Module (not a script): the pieces that evaluate_retrieval.py uses now and
the API will use in Phase 6.

How it works:
    1. load_index(): reads the matrix of chunk vectors and the chunks.
    2. embed_question(): turns the question into a vector with the SAME
       model used for the chunks (vectors of different models can't be compared).
    3. search(): exact search. Compares the question against ALL chunks with
       cosine similarity and returns the k best.

search() is isolated on purpose: to try Chroma/pgvector later, only that
function changes, and the eval measures whether Recall stays the same.
"""

import json
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# One index per embedding model (build_index.py --model small|large).
INDEX_DIRS = {
    "small": Path("data/processed/index"),        # text-embedding-3-small, the baseline
    "large": Path("data/processed/index_large"),  # text-embedding-3-large
}
# The index the API, the deploy and the eval use by default. Phase 4 adopted
# "large" (2026-12-29): Recall@20 80.5% -> 96.6%, and after relabeling the
# judge's "incorrecta" verdicts, more correct answers and no more wrong ones.
ADOPTED_EMBEDDING = "large"
INDEX_DIR = INDEX_DIRS[ADOPTED_EMBEDDING]
# The judges read the chunk texts from here (same chunks in every index).
INDEX_CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def source_label(chunk):
    """
    Builds the stable source of a chunk: law + article, or RMF + rule.
    Same format as the eval set's "sources".

    Input:
        chunk (dict): a chunk.
    Output:
        str: e.g. "LISR 113-E" or "RMF 3.13.7".
    Example:
        >>> source_label({"document": "RMF", "rule": "3.13.7"})
        'RMF 3.13.7'
    """
    # Law chunks have "article"; RMF chunks have "rule".
    if chunk["document"] == "RMF":
        return f"RMF {chunk['rule']}"
    return f"{chunk['document']} {chunk['article']}"


def normalize_rows(matrix):
    """
    Scales every row (vector) to length 1.

    Why: cosine similarity = dot product / (length_a * length_b). If every
    vector has length 1, the cosine is just the dot product, and comparing
    one question against all chunks becomes a single matrix multiplication.

    Input:
        matrix (np.ndarray): shape (rows, dimensions).
    Output:
        np.ndarray: same shape, every row with length 1.
    Example:
        >>> normalize_rows(np.array([[3.0, 4.0]]))
        array([[0.6, 0.8]])
    """
    # axis=1 -> one length per row; keepdims=True -> shape (rows, 1), so
    # dividing scales each row by ITS OWN length.
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / lengths


def load_index(index_dir=INDEX_DIR):
    """
    Reads an index built by build_index.py.

    Input:
        index_dir (Path): the index folder. Default: the baseline (small) index,
            the one the API uses. Phase 4: data/processed/index_large for the
            large embedding model.
    Output:
        tuple:
            matrix (np.ndarray): normalized chunk vectors, shape (1860, 1536).
            chunks (list[dict]): chunk i belongs to row i of the matrix.
            info (dict): how the index was made (model, dimensions...).
    Example:
        >>> matrix, chunks, info = load_index()
        >>> matrix.shape[0] == len(chunks)
        True
    """
    matrix = np.load(index_dir / "embeddings.npy")

    chunks = []
    with open(index_dir / "chunks.jsonl", encoding="utf-8") as file:
        for raw_record in file:
            chunks.append(json.loads(raw_record))

    with open(index_dir / "index_info.json", encoding="utf-8") as file:
        info = json.load(file)

    # Fail loud: if the two files are out of sync, row i would point to the
    # wrong chunk and every result would be silently wrong.
    if matrix.shape[0] != len(chunks):
        raise ValueError(f"Index out of sync: {matrix.shape[0]} vectors but {len(chunks)} chunks")

    # OpenAI vectors already have length 1, but normalizing here keeps the
    # cosine correct even if the model changes.
    return normalize_rows(matrix), chunks, info


def embed_questions(client, model, questions):
    """
    Turns questions into vectors (one API call for all of them).

    Input:
        client (openai.OpenAI): API client.
        model (str): MUST be the model the index was built with (info["model_requested"]).
        questions (list[str]): the questions.
    Output:
        np.ndarray: normalized vectors, shape (len(questions), dimensions).
    Example:
        >>> embed_questions(client, "text-embedding-3-small", ["¿Pago ISR por mi aguinaldo?"]).shape
        (1, 1536)
    """
    response = client.embeddings.create(model=model, input=questions)
    vectors = [item.embedding for item in response.data]
    return normalize_rows(np.array(vectors, dtype=np.float32))


def search(question_vector, matrix, chunks, k):
    """
    Exact search: the k chunks most similar to one question.

    Input:
        question_vector (np.ndarray): normalized vector, shape (dimensions,).
        matrix (np.ndarray): normalized chunk vectors, shape (chunks, dimensions).
        chunks (list[dict]): chunk i belongs to row i of the matrix.
        k (int): how many chunks to return.
    Output:
        list[tuple[dict, float]]: (chunk, cosine similarity), best first.
    Example:
        >>> results = search(question_vectors[0], matrix, chunks, 5)
        >>> [(source_label(chunk), round(score, 2)) for chunk, score in results][:2]
        [('LISR 93', 0.61), ('LISR 94', 0.55)]
    """
    # matrix @ vector = one dot product per chunk = one cosine per chunk
    # (all vectors have length 1). Shape: (chunks,).
    similarities = matrix @ question_vector

    # argsort sorts from LOW to HIGH and returns positions; [::-1] reverses
    # it (high to low) and [:k] keeps the k best.
    best_positions = np.argsort(similarities)[::-1][:k]

    results = []
    for position in best_positions:
        # float(): numpy number -> plain Python number (prints and saves cleanly).
        results.append((chunks[position], float(similarities[position])))
    return results
