"""
build_eval_set.py — Phase 2 (Eval set): join the three question files into
the final, frozen eval set.

    eval/questions/sources/reviewed.jsonl     (LLM-generated, reviewed)   gen-001...
    eval/questions/sources/handwritten.jsonl  (written by the user)       hw-001...
    eval/questions/sources/unanswerable.jsonl (no answer in the corpus)   na-001...
        └──> eval/questions/eval_set.jsonl

Before writing, every question is checked (fail loud: if any check fails,
nothing is written). The output is committed to git: from now on every
experiment (baseline, Phase 4 improvements) is measured on THIS file.

No LLM is called here, so running it twice gives exactly the same file.

Usage (from the project root):
    uv run python eval/build_eval_set.py
"""

import json
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_PATHS = [
    Path("eval/questions/sources/reviewed.jsonl"),
    Path("eval/questions/sources/handwritten.jsonl"),
    Path("eval/questions/sources/unanswerable.jsonl"),
]
OUTPUT_PATH = Path("eval/questions/eval_set.jsonl")
CHUNK_PATHS = [
    Path("data/processed/chunks_laws.jsonl"),
    Path("data/processed/chunks_rmf.jsonl"),
]

# Fields every question must have, whatever file it comes from.
REQUIRED_FIELDS = ["id", "question", "answer", "sources", "topic", "answerable", "origin"]

# A valid source: law/RMF + an id. e.g. "LISR 113-E", "RMF 3.13.1", "CFF 17-H Bis"
# (the id may contain a space, as in "Bis").
SOURCE_PATTERN = re.compile(r"^(LISR|CFF|RMF) \S.*$")


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_jsonl(path):
    """
    Reads a JSONL file (one JSON object per line).

    Input:
        path (Path): file to read.
    Output:
        list[dict]: one dict per line.
    Example:
        >>> len(load_jsonl(Path("eval/questions/sources/handwritten.jsonl")))
        20
    """
    records = []
    with open(path, encoding="utf-8") as file:
        for raw_record in file:
            records.append(json.loads(raw_record))
    return records


def corpus_sources():
    """
    Builds the set of every source that exists in the corpus, with the same
    format the eval uses ("LISR 113-E", "RMF 3.13.7").

    Used to catch typos: a source that is not in the corpus can never be
    retrieved, so Recall would always count that question as a miss.

    Input: none (uses CHUNK_PATHS).
    Output:
        set[str]: e.g. {"LISR 93", "CFF 27", "RMF 3.13.7", ...}
    Example:
        >>> "LISR 113-E" in corpus_sources()
        True
    """
    sources = set()
    for path in CHUNK_PATHS:
        for chunk in load_jsonl(path):
            # Law chunks have "article"; RMF chunks have "rule".
            if chunk["document"] == "RMF":
                sources.add(f"RMF {chunk['rule']}")
            else:
                sources.add(f"{chunk['document']} {chunk['article']}")
    return sources


def check_question(question, known_sources):
    """
    Checks one question and returns its problems (empty list = valid).

    Input:
        question (dict): one record of any of the input files.
        known_sources (set[str]): result of corpus_sources().
    Output:
        list[str]: problem descriptions.
    Example:
        >>> check_question({"id": "hw-001", "question": "¿...?", "answer": "...",
        ...                 "sources": ["LISR 999"], "topic": "salarios",
        ...                 "answerable": True, "origin": "handwritten"}, {"LISR 93"})
        ["hw-001: source 'LISR 999' is not in the corpus"]
    """
    question_id = question.get("id", "<no id>")

    missing = [field for field in REQUIRED_FIELDS if field not in question]
    if missing:
        # Without these fields the other checks would crash; stop here.
        return [f"{question_id}: missing fields {missing}"]

    problems = []
    if not question["question"].strip():
        problems.append(f"{question_id}: empty question")

    if question["answerable"]:
        # A question with an answer needs the answer AND where it comes from.
        if not question["answer"] or not question["answer"].strip():
            problems.append(f"{question_id}: answerable but the answer is empty")
        if not question["sources"]:
            problems.append(f"{question_id}: answerable but has no sources")
    else:
        # A question without an answer must not point to a source.
        if question["sources"]:
            problems.append(f"{question_id}: not answerable but has sources {question['sources']}")

    # trap_sources only exists in unanswerable questions; check it too.
    for source in question["sources"] + question.get("trap_sources", []):
        if not SOURCE_PATTERN.match(source):
            problems.append(f"{question_id}: bad source format '{source}'")
        elif source not in known_sources:
            problems.append(f"{question_id}: source '{source}' is not in the corpus")

    return problems


def main():
    """
    Joins the input files, checks everything and writes the eval set.

    Input: none (uses the configuration above).
    Output: none (writes OUTPUT_PATH and prints a summary).
    """
    all_questions = []
    for path in INPUT_PATHS:
        all_questions.extend(load_jsonl(path))

    known_sources = corpus_sources()

    problems = []
    for question in all_questions:
        problems.extend(check_question(question, known_sources))

    # Duplicates: the same id would mix two questions in the results; the
    # same text would count one question twice.
    seen_ids = set()
    seen_texts = set()
    for question in all_questions:
        if question["id"] in seen_ids:
            problems.append(f"duplicated id {question['id']}")
        seen_ids.add(question["id"])

        normalized_text = question["question"].strip().lower()
        if normalized_text in seen_texts:
            problems.append(f"duplicated question text: {question['question']}")
        seen_texts.add(normalized_text)

    if problems:
        print(f"{len(problems)} problems, nothing was written:")
        for problem in problems:
            print(f"  - {problem}")
        return

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for question in all_questions:
            file.write(json.dumps(question, ensure_ascii=False) + "\n")

    # Summary: how the eval set is made.
    answerable = [q for q in all_questions if q["answerable"]]
    unanswerable = [q for q in all_questions if not q["answerable"]]
    multi_source = [q for q in answerable if len(q["sources"]) > 1]
    print(f"Saved {len(all_questions)} questions -> {OUTPUT_PATH}")
    print(f"  answerable: {len(answerable)} ({len(multi_source)} with more than one source)")
    print(f"  unanswerable: {len(unanswerable)}")

    origin_counts = {}
    for question in all_questions:
        origin_counts[question["origin"]] = origin_counts.get(question["origin"], 0) + 1
    print(f"  by origin: {origin_counts}")


if __name__ == "__main__":
    main()
