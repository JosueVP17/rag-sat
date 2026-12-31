"""
ci_retrieval_check.py — Phase 7 (CI): the small eval GitHub Actions runs on every push.

What it checks: Recall@5 of the DEPLOYED retrieval (adopted index + LLM
reranker, the same functions the API uses) on the 20 hand-written questions.
If fewer than MIN_HITS of them have an expected source in the top 5, the script
exits with code 1: the GitHub check fails and Render does not deploy
(Render's Auto-Deploy is set to "After CI Checks Pass").

Decisions (fixed before running it in CI, 2026-12-30):
    - Only retrieval: about $0.03 and 2 minutes per run, and almost no noise
      (only the reranker varies between runs). It does NOT test the generation
      prompt: a prompt change still needs the full eval (generate + judges).
    - The 20 hand-written questions: the ones most like real users, and the
      hardest (90% today vs 97% for the generated ones), so a regression shows
      there first.
    - MIN_HITS = 17 of 20: today it is 18/20; one question of slack absorbs the
      reranker's noise, and any loss of 2 or more fails.

It writes no results file: its output is the log of the GitHub Actions run
and the exit code.

Usage (from the project root; needs OPENAI_API_KEY in .env or the environment):
    uv run python eval/ci_retrieval_check.py
"""

import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# The retrieval modules live in retrieval/. Python only finds modules in the
# script's own folder, so retrieval/ is added to the import folders.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "retrieval"))

from evaluate_retrieval import EVAL_SET_PATH, K, load_answerable_questions, score_question  # noqa: E402
from rerank import rerank_search  # noqa: E402
from search import embed_questions, load_index, source_label  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ORIGIN = "handwritten"  # which questions the CI uses
MIN_HITS = 17           # of the 20 hand-written questions (today: 18)


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_ci_questions(path):
    """
    Keeps the answerable questions of the CI's origin.

    Input:
        path (Path): eval_set.jsonl.
    Output:
        list[dict]: the hand-written answerable questions.
    Example:
        >>> len(load_ci_questions(EVAL_SET_PATH))
        20
    """
    questions = []
    for question in load_answerable_questions(path):
        if question["origin"] == ORIGIN:
            questions.append(question)
    return questions


def main():
    """
    Runs the deployed retrieval on the CI questions and fails below MIN_HITS.

    Input: none.
    Output: none (prints one line per question; exits with code 1 on failure).
    """
    # load_index() with no argument = search.INDEX_DIR, the index the API serves.
    matrix, chunks, index_info = load_index()
    questions = load_ci_questions(EVAL_SET_PATH)
    print(f"{len(questions)} {ORIGIN} questions, index {index_info['model_requested']}, threshold {MIN_HITS}")

    # In GitHub Actions the key comes from the environment (a repository
    # secret); locally, from .env. load_dotenv() does nothing if there is no .env.
    load_dotenv()
    client = OpenAI()
    # One call for all the questions, with the same model as the index.
    question_vectors = embed_questions(client, index_info["model_requested"],
                                       [question["question"] for question in questions])

    hits = 0
    total_cost = 0.0
    for question, question_vector in zip(questions, question_vectors):
        top_chunks, rerank_info = rerank_search(client, question["question"], question_vector,
                                                matrix, chunks, K)
        retrieved_sources = [source_label(chunk) for chunk, score in top_chunks]
        hit_any, hit_all = score_question(question["sources"], retrieved_sources)
        total_cost += rerank_info["cost_usd"]
        if hit_any:
            hits += 1
            print(f"  ok    {question['id']}")
        else:
            print(f"  MISS  {question['id']} expected {question['sources']} got {retrieved_sources}")

    print(f"\nRecall@{K}: {hits}/{len(questions)} (threshold {MIN_HITS}), reranker cost ${total_cost:.4f}")
    if hits < MIN_HITS:
        print("FAILED: retrieval got worse than the threshold.")
        # Exit code 1 = failure: GitHub marks the check red, Render won't deploy.
        sys.exit(1)
    print("PASSED")


if __name__ == "__main__":
    main()
