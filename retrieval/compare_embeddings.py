"""
compare_embeddings.py — Phase 4 experiment: text-embedding-3-small vs -large.

Question: does the large embedding model raise the CEILING of the reranker?
The reranker only reorders the embedding top-20, so if the right chunk is not
in the top-20 nothing downstream can fix it. Recall@20 measures that ceiling.

Adoption criterion, fixed BEFORE running (2026-12-29):
    large Recall@20 (any) >= 74 of 87 answerable questions (+4 net vs small's 70),
    AND the hand-written questions' Recall@20 does not go down.
Only if it passes is the full pipeline (reranker + generation + judge) run.

What it does, for each model:
    1. load_index() of that model (same chunks, same order: build_index.py checks it).
    2. Embed the 87 answerable questions with THAT model (vectors of different
       models cannot be compared).
    3. Exact cosine search, top-20; a question is a hit at k if at least one
       expected source is in the top-k ("any", the same rule as evaluate_retrieval.py).
Then it lists the questions each model wins over the other.

No LLM judge is involved: retrieval is measured against the expected sources.

Output: eval/results/retrieval/embeddings_small_vs_large.json (refuses to overwrite).

Usage (from the project root, after build_index.py --model large):
    uv run python retrieval/compare_embeddings.py
"""

import json
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from evaluate_retrieval import EVAL_SET_PATH, load_answerable_questions, score_question
from search import INDEX_DIRS, embed_questions, load_index, search, source_label


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OUTPUT_PATH = Path("eval/results/retrieval/embeddings_small_vs_large.json")

CUTOFFS = [5, 20]  # Recall@5 (what the generator would get) and Recall@20 (reranker ceiling)

# Criterion fixed before running (see the module docstring).
MIN_LARGE_HITS_AT_20 = 74


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def hits_per_question(client, model_key, questions):
    """
    Searches every question with one embedding model and records its hits.

    Input:
        client (openai.OpenAI): API client.
        model_key (str): "small" or "large" (a key of search.INDEX_DIRS).
        questions (list[dict]): the answerable questions.
    Output:
        tuple:
            hits (dict[str, dict[int, bool]]): {question_id: {5: hit, 20: hit}}.
            info (dict): the index's index_info.json.
    Example:
        >>> hits, info = hits_per_question(client, "small", questions)
        >>> hits["hw-014"]
        {5: False, 20: True}
    """
    matrix, chunks, info = load_index(INDEX_DIRS[model_key])
    # One API call for all questions, with the SAME model the index was built with.
    question_vectors = embed_questions(client, info["model_requested"], [q["question"] for q in questions])

    hits = {}
    for question, question_vector in zip(questions, question_vectors):
        top_chunks = search(question_vector, matrix, chunks, max(CUTOFFS))
        retrieved_sources = [source_label(chunk) for chunk, score in top_chunks]
        hits[question["id"]] = {}
        for k in CUTOFFS:
            # [:k]: the top-k is the first k of the top-20 (search returns best first).
            hit_any, hit_all = score_question(question["sources"], retrieved_sources[:k])
            hits[question["id"]][k] = hit_any
    return hits, info


def recall_by_origin(hits, questions, k):
    """
    Recall@k (any) for all questions and by origin.

    Input:
        hits (dict): output of hits_per_question().
        questions (list[dict]): the answerable questions (with "origin").
        k (int): 5 or 20.
    Output:
        dict: {"all": {"hits": int, "of": int, "recall": float}, "generated": {...}, "handwritten": {...}}.
    Example:
        >>> recall_by_origin(hits, questions, 20)["all"]
        {'hits': 70, 'of': 87, 'recall': 0.805}
    """
    groups = {"all": [], "generated": [], "handwritten": []}
    for question in questions:
        groups["all"].append(question)
        groups[question["origin"]].append(question)

    summary = {}
    for name, group in groups.items():
        group_hits = sum(1 for question in group if hits[question["id"]][k])
        summary[name] = {"hits": group_hits, "of": len(group), "recall": round(group_hits / len(group), 3)}
    return summary


def wins(hits_a, hits_b, questions, k):
    """
    The questions model A finds at k and model B does not.

    Input:
        hits_a, hits_b (dict): outputs of hits_per_question().
        questions (list[dict]): the answerable questions.
        k (int): 5 or 20.
    Output:
        list[str]: question ids, in eval set order.
    Example:
        >>> wins(hits_large, hits_small, questions, 20)
        ['gen-031', 'hw-007']
    """
    ids = []
    for question in questions:
        if hits_a[question["id"]][k] and not hits_b[question["id"]][k]:
            ids.append(question["id"])
    return ids


def main():
    """
    Compares both embedding models and checks the pre-registered criterion.

    Input: none (needs both indexes built).
    Output: none (writes OUTPUT_PATH and prints a summary).
    """
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"{OUTPUT_PATH} already exists. Delete it on purpose to compare again.")

    questions = load_answerable_questions(EVAL_SET_PATH)
    load_dotenv()
    client = OpenAI()

    hits = {}
    infos = {}
    for model_key in ["small", "large"]:
        hits[model_key], infos[model_key] = hits_per_question(client, model_key, questions)

    recalls = {}
    for model_key in ["small", "large"]:
        recalls[model_key] = {}
        for k in CUTOFFS:
            recalls[model_key][f"at_{k}"] = recall_by_origin(hits[model_key], questions, k)

    comparison = {}
    for k in CUTOFFS:
        comparison[f"at_{k}"] = {
            "large_wins": wins(hits["large"], hits["small"], questions, k),
            "small_wins": wins(hits["small"], hits["large"], questions, k),
        }

    large_at_20 = recalls["large"]["at_20"]
    small_at_20 = recalls["small"]["at_20"]
    passes_total = large_at_20["all"]["hits"] >= MIN_LARGE_HITS_AT_20
    passes_handwritten = large_at_20["handwritten"]["hits"] >= small_at_20["handwritten"]["hits"]

    output = {
        "config": {
            "eval_set": EVAL_SET_PATH.as_posix(),
            "models": {key: infos[key]["model_used"] for key in infos},
            "dimensions": {key: infos[key]["dimensions"] for key in infos},
            "index_cost_usd": {key: infos[key]["cost_usd"] for key in infos},
            "metric": "Recall@k any: at least one expected source in the top-k",
            "date": date.today().isoformat(),
        },
        "criterion": {
            "rule": (f"large Recall@20 >= {MIN_LARGE_HITS_AT_20}/87 AND hand-written "
                     "Recall@20 does not go down (fixed before running)"),
            "passes_total": passes_total,
            "passes_handwritten": passes_handwritten,
            "passes": passes_total and passes_handwritten,
        },
        "recall": recalls,
        "per_question_wins": comparison,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    for k in CUTOFFS:
        print(f"\nRecall@{k} (any)       small            large")
        for group in ["all", "generated", "handwritten"]:
            small = recalls["small"][f"at_{k}"][group]
            large = recalls["large"][f"at_{k}"][group]
            print(f"  {group:<12} {small['hits']:>3}/{small['of']} ({small['recall']:.1%})   "
                  f"{large['hits']:>3}/{large['of']} ({large['recall']:.1%})")
        print(f"  large wins: {comparison[f'at_{k}']['large_wins']}")
        print(f"  small wins: {comparison[f'at_{k}']['small_wins']}")
    print(f"\nCriterion: {output['criterion']['rule']}")
    print(f"  total ok: {passes_total} | hand-written ok: {passes_handwritten} -> PASSES: {output['criterion']['passes']}")
    print(f"Saved -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
