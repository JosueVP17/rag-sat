"""
generate_answers.py — runs the RAG (pipeline.py) over every question of the eval set.

For EVERY question of the eval set (answerable AND unanswerable):
    1. answer_question() (pipeline.py): embed -> retrieve top-k -> LLM answer
       with citations per sentence. The SAME function the API uses, so the
       metrics measure the code that is deployed.
    2. Save the answer next to the expected answer, what was retrieved,
       latency, tokens and cost.

This script does NOT grade the answers. judge_answers.py (correctness) and
judge_faithfulness.py (every sentence backed by its citations) do that later,
so the grading can change and run again while the answers stay fixed.

Retrieval method (--method), the same options as evaluate_retrieval.py:
    embeddings (default): Phase 3 baseline, search().
    rerank:               Phase 4 (adopted), embedding top-20 reordered by an LLM.
The reranker's time and cost are counted as part of retrieval.

Embedding model (--embedding), the indexes built by build_index.py:
    small: text-embedding-3-small, data/processed/index/ (the baseline).
    large: text-embedding-3-large, data/processed/index_large/. Adds "_large"
           to the folder name.
Default: search.ADOPTED_EMBEDDING, the index the API uses (large since Phase 4).

Repeated run (--run N, default 1): the LLM calls are not deterministic, so the
same configuration can give different verdicts. A second run measures that
noise. Run 1 adds nothing to the folder name; run 2 adds "_run2", and so on.

Output: eval/results/generation/<method>_prompt_<PROMPT_VERSION>/answers.jsonl,
one line per question; e.g. generation/rerank_prompt_v3/answers.jsonl. One
folder per configuration: the judges later write graded.json and
faithfulness.json next to it. The script refuses to overwrite it.

Usage (from the project root, after build_index.py and build_eval_set.py):
    uv run python generation/generate_answers.py --method rerank
    uv run python generation/generate_answers.py --method rerank --embedding large
    uv run python generation/generate_answers.py --method rerank --embedding large --run 2
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# pipeline.py is in this same folder (generation/), so Python finds it directly.
# Importing it also adds retrieval/ to the import folders (see pipeline.py).
from pipeline import MODEL, PROMPT_VERSION, answer_question
from search import ADOPTED_EMBEDDING, INDEX_DIRS, load_index, source_label


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EVAL_SET_PATH = Path("eval/questions/eval_set.jsonl")
GENERATION_RESULTS_DIR = Path("eval/results/generation")


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_eval_set(path):
    """
    Reads every question of the eval set (answerable and unanswerable).

    Input:
        path (Path): e.g. Path("eval/questions/eval_set.jsonl").
    Output:
        list[dict]: the questions, in file order.
    Example:
        >>> len(load_eval_set(EVAL_SET_PATH))
        102
    """
    questions = []
    with open(path, encoding="utf-8") as file:
        for raw_record in file:
            questions.append(json.loads(raw_record))
    return questions


def main():
    """
    Answers every eval question and saves the results.

    Input: none (uses the configuration above and --method).
    Output: none (writes <method>_prompt_<PROMPT_VERSION>/answers.jsonl and prints a short summary).
    """
    # argparse reads options from the command line: --method rerank.
    parser = argparse.ArgumentParser(description="Answer every eval question.")
    parser.add_argument("--method", choices=["embeddings", "rerank"], default="embeddings")
    parser.add_argument("--embedding", choices=list(INDEX_DIRS), default=ADOPTED_EMBEDDING)
    parser.add_argument("--run", type=int, default=1)
    arguments = parser.parse_args()
    method = arguments.method
    embedding = arguments.embedding
    run = arguments.run

    # One folder per configuration, e.g. eval/results/generation/rerank_prompt_v3/
    # or rerank_large_prompt_v3/. "small" adds nothing, so older folders keep their names.
    if embedding == "small":
        configuration = f"{method}_prompt_{PROMPT_VERSION}"
    else:
        configuration = f"{method}_{embedding}_prompt_{PROMPT_VERSION}"
    # Run 1 keeps the plain name, so the folders of earlier runs stay valid.
    if run > 1:
        configuration = f"{configuration}_run{run}"
    output_path = GENERATION_RESULTS_DIR / configuration / "answers.jsonl"

    # Same rule as generate_questions.py: never overwrite results by accident.
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists. Delete it on purpose to regenerate.")

    # Created ONCE and reused for every question (same as the API does at startup).
    # answer_question() embeds each question with index_info["model_requested"],
    # so loading the large index is all it takes to switch embedding model.
    matrix, chunks, index_info = load_index(INDEX_DIRS[embedding])
    questions = load_eval_set(EVAL_SET_PATH)
    print(f"{len(questions)} questions, index with {len(chunks)} chunks, model {MODEL}, "
          f"method {method}, embedding {index_info['model_requested']}, prompt {PROMPT_VERSION}")

    load_dotenv()
    client = OpenAI()

    results = []
    for number, question in enumerate(questions, start=1):
        answered = answer_question(question["question"], client, matrix, chunks, index_info, method)

        results.append({
            "id": question["id"],
            "method": method,
            "prompt_version": PROMPT_VERSION,
            "embedding_model": index_info["model_requested"],
            "origin": question["origin"],
            "topic": question["topic"],
            "answerable": question["answerable"],
            # .get(): only unanswerable questions have "type" and "trap_sources".
            "type": question.get("type"),
            "question": question["question"],
            "expected_answer": question["answer"],
            "expected_sources": question["sources"],
            "trap_sources": question.get("trap_sources", []),
            "retrieved": [
                {"chunk_id": chunk["chunk_id"], "source": source_label(chunk), "score": round(score, 4)}
                for chunk, score in answered["top_chunks"]
            ],
            "sentences": answered["sentences"],
            "answer": answered["answer"],
            "citations": answered["citations"],
            "abstained": answered["abstained"],
            "model_requested": answered["model_requested"],
            "model_used": answered["model_used"],
            "input_tokens": answered["input_tokens"],
            "output_tokens": answered["output_tokens"],
            # Total cost of answering this question: generation + reranker (0 without it).
            "cost_usd": answered["cost_usd"],
            "rerank_cost_usd": answered["rerank_cost_usd"],
            "retrieval_seconds": round(answered["retrieval_seconds"], 3),
            "generation_seconds": round(answered["generation_seconds"], 3),
            "latency_seconds": round(answered["latency_seconds"], 3),
        })
        print(f"  [{number}/{len(questions)}] {question['id']} abstained={answered['abstained']} "
              f"citations={answered['citations']}")

    # Written only at the end (all or nothing): a crash in question 80 leaves
    # no half file that a judge could mistake for a full run.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    total_cost = sum(result["cost_usd"] for result in results)
    abstentions = sum(1 for result in results if result["abstained"])
    print(f"\nAbstained in {abstentions}/{len(results)} questions, total cost ${total_cost:.4f}")
    print(f"Saved -> {output_path}")


if __name__ == "__main__":
    main()
