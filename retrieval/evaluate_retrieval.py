"""
evaluate_retrieval.py — Phase 3 (Baseline): measure retrieval alone (Recall@k).

For every ANSWERABLE question of the eval set:
    1. Embed the question (same model as the index).
    2. Retrieve the top-k chunks with search().
    3. Turn them into stable sources ("LISR 93") and compare with the
       question's expected "sources".

Metrics:
    Recall@k "any" (main):      hit if AT LEAST ONE expected source is in the top-k.
    Recall@k "all" (secondary): hit only if EVERY expected source is in the top-k.
                                Catches cases like gen-015 (needs LISR 113-F AND RMF 3.13.7).
Reported overall and by origin (generated vs handwritten): generated
questions borrow words from their chunk, so they tend to look easier.

Unanswerable questions are skipped: they have no source. They are measured
with abstention in step 2 (generation).

Methods (--method):
    embeddings (default): the Phase 3 baseline, search() from search.py.
    hybrid:               Phase 4, embeddings + BM25 fused with RRF (hybrid.py).
    rerank:               Phase 4, embedding top-20 reordered by an LLM (rerank.py).
All use the SAME eval set, k and metrics, so their numbers compare directly.

Output: one file per method (config + metrics + every question):
    embeddings -> eval/results/retrieval/embeddings.json   (baseline)
    hybrid     -> eval/results/retrieval/hybrid.json
    rerank     -> eval/results/retrieval/rerank.json

Usage (from the project root, after build_index.py):
    uv run python retrieval/evaluate_retrieval.py
    uv run python retrieval/evaluate_retrieval.py --method hybrid
    uv run python retrieval/evaluate_retrieval.py --method rerank
    uv run python retrieval/evaluate_retrieval.py --method rerank --embedding large

Index (--embedding small|large, default small): small writes the file in
OUTPUT_PATHS (the Phase 3-4 results); large adds "_large" (e.g. rerank_large.json).
"""

import argparse
import json
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from hybrid import CANDIDATES, RRF_K, build_bm25, hybrid_search
from rerank import CANDIDATES as RERANK_CANDIDATES
from rerank import RERANK_MODEL, rerank_search
from search import INDEX_DIRS, embed_questions, load_index, search, source_label


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EVAL_SET_PATH = Path("eval/questions/eval_set.jsonl")
# One output file per method, so running one never overwrites the other.
RETRIEVAL_RESULTS_DIR = Path("eval/results/retrieval")
OUTPUT_PATHS = {
    "embeddings": RETRIEVAL_RESULTS_DIR / "embeddings.json",
    "hybrid": RETRIEVAL_RESULTS_DIR / "hybrid.json",
    "rerank": RETRIEVAL_RESULTS_DIR / "rerank.json",
}

# How each method searches, saved in the results config.
SEARCH_DESCRIPTIONS = {
    "embeddings": "exact (cosine, numpy)",
    "hybrid": f"embeddings top-{CANDIDATES} + BM25 top-{CANDIDATES}, fused with RRF (k={RRF_K})",
    "rerank": f"embeddings top-{RERANK_CANDIDATES}, reordered listwise by {RERANK_MODEL}",
}

K = 5  # top-k chunks retrieved per question (Recall@5)


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_answerable_questions(path):
    """
    Reads the eval set and keeps only the questions that have an answer.

    Input:
        path (Path): eval_set.jsonl.
    Output:
        list[dict]: answerable questions.
    Example:
        >>> len(load_answerable_questions(EVAL_SET_PATH))
        87
    """
    questions = []
    with open(path, encoding="utf-8") as file:
        for raw_record in file:
            question = json.loads(raw_record)
            if question["answerable"]:
                questions.append(question)
    return questions


def score_question(expected_sources, retrieved_sources):
    """
    Decides if one question is a hit under both definitions.

    Input:
        expected_sources (list[str]): the question's "sources".
        retrieved_sources (list[str]): sources of the top-k chunks (may repeat:
            two chunks of the same long article give the same source).
    Output:
        tuple[bool, bool]: (hit_any, hit_all).
    Example:
        >>> score_question(["LISR 113-F", "RMF 3.13.7"], ["LISR 113-F", "LISR 113-E"])
        (True, False)
    """
    found = []
    for source in expected_sources:
        if source in retrieved_sources:
            found.append(source)

    hit_any = len(found) >= 1
    hit_all = len(found) == len(expected_sources)
    return hit_any, hit_all


def recall(results, hit_field):
    """
    Fraction of questions that are a hit.

    Input:
        results (list[dict]): per-question results (each has "hit_any" and "hit_all").
        hit_field (str): "hit_any" or "hit_all".
    Output:
        float: from 0.0 to 1.0; 0.0 if there are no results.
    Example:
        >>> recall([{"hit_any": True}, {"hit_any": False}], "hit_any")
        0.5
    """
    if not results:
        return 0.0
    hits = 0
    for result in results:
        if result[hit_field]:
            hits += 1
    return hits / len(results)


def summarize(results):
    """
    Computes both recalls for a group of questions.

    Input:
        results (list[dict]): per-question results.
    Output:
        dict: {"questions": n, "recall_any": float, "recall_all": float}.
    Example:
        >>> summarize([{"hit_any": True, "hit_all": False}])
        {'questions': 1, 'recall_any': 1.0, 'recall_all': 0.0}
    """
    return {
        "questions": len(results),
        "recall_any": round(recall(results, "hit_any"), 3),
        "recall_all": round(recall(results, "hit_all"), 3),
    }


def main():
    """
    Runs the retrieval eval, prints the metrics and saves everything.

    Input: none (uses the configuration above).
    Output: none (writes the method's file in OUTPUT_PATHS).
    """
    # argparse reads options from the command line: --method hybrid.
    parser = argparse.ArgumentParser(description="Measure retrieval Recall@k.")
    parser.add_argument("--method", choices=["embeddings", "hybrid", "rerank"], default="embeddings")
    parser.add_argument("--embedding", choices=list(INDEX_DIRS), default="small")
    arguments = parser.parse_args()
    method = arguments.method
    embedding = arguments.embedding
    # "small" keeps the original file names, so earlier results stay valid.
    if embedding == "small":
        output_path = OUTPUT_PATHS[method]
    else:
        output_path = RETRIEVAL_RESULTS_DIR / f"{method}_{embedding}.json"
    # Same rule as the other eval scripts: never overwrite results by accident.
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists. Delete it on purpose to measure again.")

    matrix, chunks, index_info = load_index(INDEX_DIRS[embedding])
    questions = load_answerable_questions(EVAL_SET_PATH)
    print(f"{len(questions)} answerable questions, index with {len(chunks)} chunks ({index_info['model_requested']})")

    load_dotenv()
    client = OpenAI()
    # The questions MUST use the same model as the chunks.
    question_vectors = embed_questions(client, index_info["model_requested"],
                                       [question["question"] for question in questions])

    # The BM25 index is only needed (and built) for the hybrid method.
    if method == "hybrid":
        bm25 = build_bm25(chunks)

    results = []
    for question, question_vector in zip(questions, question_vectors):
        # Only the reranker returns extra info (its ranking, tokens, cost).
        rerank_info = None
        if method == "hybrid":
            top_chunks = hybrid_search(question["question"], question_vector, matrix, chunks, bm25, K)
        elif method == "rerank":
            top_chunks, rerank_info = rerank_search(client, question["question"], question_vector,
                                                    matrix, chunks, K)
        else:
            top_chunks = search(question_vector, matrix, chunks, K)
        retrieved_sources = [source_label(chunk) for chunk, score in top_chunks]
        hit_any, hit_all = score_question(question["sources"], retrieved_sources)

        results.append({
            "id": question["id"],
            "origin": question["origin"],
            "topic": question["topic"],
            "question": question["question"],
            "expected_sources": question["sources"],
            "retrieved": [
                {"chunk_id": chunk["chunk_id"], "source": source_label(chunk), "score": round(score, 4)}
                for chunk, score in top_chunks
            ],
            "hit_any": hit_any,
            "hit_all": hit_all,
            "rerank": rerank_info,
        })

    # Metrics overall and by origin.
    metrics = {"overall": summarize(results)}
    for origin in ["generated", "handwritten"]:
        origin_results = [result for result in results if result["origin"] == origin]
        metrics[origin] = summarize(origin_results)

    # Reranker cost and latency: the price of the improvement, measured too.
    if method == "rerank":
        rerank_seconds = sorted(result["rerank"]["seconds"] for result in results)
        metrics["rerank"] = {
            "cost_usd_total": round(sum(result["rerank"]["cost_usd"] for result in results), 4),
            "seconds_median": rerank_seconds[len(rerank_seconds) // 2],
            "seconds_max": rerank_seconds[-1],
            "questions_with_filled_places": sum(1 for result in results if result["rerank"]["filled"] > 0),
            "model_used": results[0]["rerank"]["model_used"],
        }

    output = {
        "config": {
            "method": method,
            "k": K,
            "embedding_model": index_info["model_requested"],
            "embedding_model_used": index_info["model_used"],
            "embedded_text": index_info["embedded_text"],
            "search": SEARCH_DESCRIPTIONS[method],
            "eval_set": str(EVAL_SET_PATH),
            "date": date.today().isoformat(),
        },
        "metrics": metrics,
        "questions": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    print(f"\nRecall@{K}            any     all   (questions)")
    for group in ["overall", "generated", "handwritten"]:
        values = metrics[group]
        print(f"  {group:<12}      {values['recall_any']:.3f}   {values['recall_all']:.3f}   ({values['questions']})")

    misses = [result for result in results if not result["hit_any"]]
    print(f"\nMisses (no expected source in top-{K}): {len(misses)}")
    for result in misses:
        retrieved = ", ".join(item["source"] for item in result["retrieved"])
        print(f"  {result['id']} expected {result['expected_sources']} got [{retrieved}]")

    if method == "rerank":
        print(f"\nReranker: {metrics['rerank']}")
    print(f"\nSaved -> {output_path}")


if __name__ == "__main__":
    main()
