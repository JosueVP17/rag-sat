"""
hybrid.py — Phase 4 (Improvements): hybrid search = embeddings + BM25, fused with RRF.

Module (not a script), used by evaluate_retrieval.py --method hybrid.

Why: embeddings search by MEANING and miss exact terms ("113-E", "SAR92",
"CFDI"); BM25 searches by EXACT WORDS and misses synonyms ("sueldo" vs
"salarios"). Each one covers the other's weak spot.

How it works:
    1. tokenize(): lowercase, no accents, words; keeps "113-e" as ONE token.
    2. build_bm25(): BM25 index of all chunk texts (in memory, < 1 s).
    3. hybrid_search(): each searcher returns its top CANDIDATES chunks;
       rrf_fuse() merges both lists by POSITION; the top k are returned.
"""

import re
import unicodedata

import numpy as np
from rank_bm25 import BM25Okapi

from search import search


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Chunks each searcher brings before fusing. With only k=5 per list, a chunk
# that is 6th in BOTH lists could never win by consensus.
CANDIDATES = 20

# The constant of RRF: score = sum of 1 / (RRF_K + position). 60 is the value
# of the original paper (Cormack et al., 2009); it is not tuned on our eval.
RRF_K = 60

# A token = letters/digits, optionally joined by hyphens: "113-e", "17-h",
# "isr". \w also matches digits and "_"; (?:-\w+)* means "zero or more
# groups of a hyphen followed by letters/digits".
TOKEN_PATTERN = re.compile(r"\w+(?:-\w+)*")


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def strip_accents(text):
    """
    Removes accents so "Régimen" and "regimen" become the same word.

    Input:
        text (str): any text.
    Output:
        str: the same text without accent marks (also "ñ" -> "n").
    Example:
        >>> strip_accents("régimen, enajenación, año")
        'regimen, enajenacion, ano'
    """
    # NFD splits "é" into "e" + an accent mark; the accent marks have the
    # Unicode category "Mn" (Mark, nonspacing), so we drop those.
    decomposed = unicodedata.normalize("NFD", text)
    kept_characters = []
    for character in decomposed:
        if unicodedata.category(character) != "Mn":
            kept_characters.append(character)
    return "".join(kept_characters)


def tokenize(text):
    """
    Splits a text into the tokens BM25 compares. Questions and chunks MUST
    use this same function, or their words would not match.

    Input:
        text (str): a question or a chunk text.
    Output:
        list[str]: lowercase tokens without accents.
    Example:
        >>> tokenize("Artículo 113-E. Régimen Simplificado de Confianza")
        ['articulo', '113-e', 'regimen', 'simplificado', 'de', 'confianza']
    """
    clean_text = strip_accents(text.lower())
    return TOKEN_PATTERN.findall(clean_text)


def build_bm25(chunks):
    """
    Builds the BM25 index over the chunk texts.

    Input:
        chunks (list[dict]): the index chunks (same order as the embeddings matrix).
    Output:
        BM25Okapi: position i of its scores belongs to chunks[i].
    Example:
        >>> bm25 = build_bm25(chunks)
        >>> len(bm25.get_scores(["isr"])) == len(chunks)
        True
    """
    tokenized_chunks = []
    for chunk in chunks:
        tokenized_chunks.append(tokenize(chunk["text"]))
    return BM25Okapi(tokenized_chunks)


def bm25_search(question, bm25, chunks, n):
    """
    Keyword search: the n chunks with the highest BM25 score.

    Input:
        question (str): the user's question.
        bm25 (BM25Okapi): output of build_bm25(chunks).
        chunks (list[dict]): the same chunks used to build bm25.
        n (int): how many chunks to return.
    Output:
        list[tuple[dict, float]]: (chunk, BM25 score), best first.
    Example:
        >>> # RMF rules that CITE "artículo 113-E" many times beat the article itself.
        >>> [source_label(c) for c, s in bm25_search("¿Qué dice el artículo 113-E?", bm25, chunks, 2)]
        ['RMF 3.13.7', 'RMF 3.13.26']
    """
    # One score per chunk, same order as chunks.
    scores = bm25.get_scores(tokenize(question))

    # Same trick as search(): argsort sorts low -> high, [::-1] reverses it,
    # [:n] keeps the n best positions.
    best_positions = np.argsort(scores)[::-1][:n]

    results = []
    for position in best_positions:
        results.append((chunks[position], float(scores[position])))
    return results


def rrf_fuse(ranked_lists, rrf_k):
    """
    Reciprocal Rank Fusion: merges several ranked lists using only POSITIONS.

    Each chunk gets 1 / (rrf_k + position) from every list where it appears
    (position starts at 1). A chunk in both lists adds two terms, so
    consensus between searchers wins. Scores are ignored on purpose: cosine
    (0 to 1) and BM25 (no upper limit) are not comparable.

    Input:
        ranked_lists (list[list[tuple[dict, float]]]): e.g. [embedding results, BM25 results].
        rrf_k (int): the RRF constant (RRF_K).
    Output:
        list[tuple[dict, float]]: (chunk, RRF score), best first, each chunk once.
    Example:
        >>> # 113-E: 2nd in embeddings + 1st in BM25 = 1/62 + 1/61
        >>> round(rrf_fuse([[(a, .9), (e, .8)], [(e, 12.0)]], 60)[0][1], 4)
        0.0325
    """
    # chunk_id -> RRF score, and chunk_id -> chunk (to return the chunk itself).
    scores = {}
    chunks_by_id = {}
    for ranked_list in ranked_lists:
        # enumerate(..., start=1): position 1 for the best chunk, as in the formula.
        for position, (chunk, original_score) in enumerate(ranked_list, start=1):
            chunk_id = chunk["chunk_id"]
            if chunk_id not in scores:
                scores[chunk_id] = 0.0
                chunks_by_id[chunk_id] = chunk
            scores[chunk_id] += 1 / (rrf_k + position)

    # sorted(..., key=..., reverse=True): order the ids by their score, high to low.
    ordered_ids = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)

    fused = []
    for chunk_id in ordered_ids:
        fused.append((chunks_by_id[chunk_id], scores[chunk_id]))
    return fused


def hybrid_search(question, question_vector, matrix, chunks, bm25, k):
    """
    Hybrid search: top CANDIDATES from embeddings + top CANDIDATES from BM25,
    fused with RRF, then the k best.

    Input:
        question (str): the question text (for BM25).
        question_vector (np.ndarray): its normalized embedding (for search()).
        matrix (np.ndarray): normalized chunk vectors.
        chunks (list[dict]): chunk i belongs to row i of matrix and position i of bm25.
        bm25 (BM25Okapi): output of build_bm25(chunks).
        k (int): how many chunks to return.
    Output:
        list[tuple[dict, float]]: (chunk, RRF score), best first. Same shape as
        search(), so the rest of the pipeline does not change.
    Example:
        >>> results = hybrid_search(question, question_vector, matrix, chunks, bm25, 5)
        >>> len(results)
        5
    """
    embedding_results = search(question_vector, matrix, chunks, CANDIDATES)
    keyword_results = bm25_search(question, bm25, chunks, CANDIDATES)
    fused = rrf_fuse([embedding_results, keyword_results], RRF_K)
    return fused[:k]
