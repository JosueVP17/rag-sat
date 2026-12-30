"""
review_questions.py — Phase 2 (Eval set): human review of the generated questions.

Two steps, chosen with an argument:

    uv run python eval/review_questions.py export
        questions/sources/generated.jsonl -> questions/review/questions_review.csv
        Open the CSV in Excel and fill in the review columns.

    uv run python eval/review_questions.py import
        questions/review/questions_review.csv -> questions/sources/reviewed.jsonl
        Validates every row and keeps only the non-discarded questions.

Review criteria (one decision per question):
    1. Would an ordinary persona física ask it?
    2. Is the answer correct according to the law text (column chunk_text)?
    3. Is there another valid source to add (column extra_sources)?
    decision = aceptar | corregir | descartar

generated.jsonl is never modified: it stays as the raw LLM output,
so the review can always be compared against it.
"""

import csv
import json
import re
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GENERATED_PATH = Path("eval/questions/sources/generated.jsonl")
REVIEW_CSV_PATH = Path("eval/questions/review/questions_review.csv")
REVIEWED_PATH = Path("eval/questions/sources/reviewed.jsonl")
CHUNK_PATHS = [
    Path("data/processed/chunks_laws.jsonl"),
    Path("data/processed/chunks_rmf.jsonl"),
]

VALID_DECISIONS = ["aceptar", "corregir", "descartar"]

# A valid source: law/RMF + an id. e.g. "LISR 113-E", "RMF 3.13.1", "CFF 17-H Bis"
# (the id may contain a space, as in "Bis").
SOURCE_PATTERN = re.compile(r"^(LISR|CFF|RMF) \S.*$")

# Separator for several sources inside ONE CSV cell: "LISR 93; RMF 3.11.2".
SOURCES_SEPARATOR = ";"

# "utf-8-sig" writes an invisible mark (BOM) at the start of the file. Excel
# needs it to show accents correctly; without it "artículo" -> "artÃ­culo".
CSV_ENCODING = "utf-8-sig"

# Column order of the CSV. The last three are the ones the reviewer fills.
# question and answer can also be edited (decision "corregir").
CSV_COLUMNS = [
    "id", "topic", "sources", "word_overlap", "question", "answer", "chunk_text",
    "decision", "extra_sources", "notes",
]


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
        >>> len(load_jsonl(Path("eval/questions/sources/generated.jsonl")))
        80
    """
    records = []
    with open(path, encoding="utf-8") as file:
        for raw_record in file:
            records.append(json.loads(raw_record))
    return records


def load_chunk_texts():
    """
    Builds a lookup table chunk_id -> chunk text, from laws + RMF chunks.

    Input: none (uses CHUNK_PATHS).
    Output:
        dict[str, str]: e.g. {"LISR-93-0": "Artículo 93. No se pagará..."}
    Example:
        >>> load_chunk_texts()["LISR-93-0"][:12]
        'Artículo 93.'
    """
    texts = {}
    for path in CHUNK_PATHS:
        for chunk in load_jsonl(path):
            texts[chunk["chunk_id"]] = chunk["text"]
    return texts


def split_sources(cell):
    """
    Turns a CSV cell with sources into a clean list.

    Input:
        cell (str): e.g. "LISR 93; RMF 3.11.2" or "" (empty).
    Output:
        list[str]: e.g. ["LISR 93", "RMF 3.11.2"]; [] if the cell is empty.
    Example:
        >>> split_sources(" LISR 93 ;RMF 3.11.2 ")
        ['LISR 93', 'RMF 3.11.2']
    """
    sources = []
    for piece in cell.split(SOURCES_SEPARATOR):
        piece = piece.strip()
        if piece:  # skip empty pieces, e.g. from a trailing ";"
            sources.append(piece)
    return sources


def export_review_csv():
    """
    Writes the CSV the reviewer opens in Excel.

    Each row = one generated question + the text of the chunk it came from
    (to check the answer) + empty review columns.

    Input: none (reads GENERATED_PATH and the chunk files).
    Output: none (writes REVIEW_CSV_PATH).
    """
    # Safety: the CSV holds the reviewer's work. Never overwrite it.
    if REVIEW_CSV_PATH.exists():
        print(f"{REVIEW_CSV_PATH} already exists (it may hold your review). Delete it first to export again.")
        return

    questions = load_jsonl(GENERATED_PATH)
    chunk_texts = load_chunk_texts()

    REVIEW_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    # newline="" is required by the csv module: it writes its own line endings.
    with open(REVIEW_CSV_PATH, "w", encoding=CSV_ENCODING, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for question in questions:
            writer.writerow({
                "id": question["id"],
                "topic": question["topic"],
                "sources": f"{SOURCES_SEPARATOR} ".join(question["sources"]),
                "word_overlap": question["word_overlap"],
                "question": question["question"],
                "answer": question["answer"],
                "chunk_text": chunk_texts[question["chunk_id"]],
                "decision": "",
                "extra_sources": "",
                "notes": "",
            })

    print(f"Exported {len(questions)} questions -> {REVIEW_CSV_PATH}")
    print('In Excel, save with "Guardar como" -> "CSV UTF-8 (delimitado por comas)".')


def validate_row(row):
    """
    Checks one reviewed CSV row and returns its problems (empty = valid).

    Input:
        row (dict): one CSV row, as csv.DictReader gives it.
    Output:
        list[str]: problem descriptions; [] if the row is valid.
    Example:
        >>> validate_row({"id": "gen-001", "decision": "", "extra_sources": "", "question": "x", "answer": "y"})
        ["gen-001: decision is empty (use aceptar, corregir or descartar)"]
    """
    problems = []
    decision = row["decision"].strip().lower()

    if decision == "":
        problems.append(f"{row['id']}: decision is empty (use aceptar, corregir or descartar)")
    elif decision not in VALID_DECISIONS:
        problems.append(f"{row['id']}: unknown decision '{row['decision']}'")

    for source in split_sources(row["extra_sources"]):
        if not SOURCE_PATTERN.match(source):
            problems.append(f"{row['id']}: bad source '{source}' (expected e.g. 'LISR 93' or 'RMF 3.13.1')")

    # A kept question can't have an empty question or answer.
    if decision != "descartar":
        if not row["question"].strip() or not row["answer"].strip():
            problems.append(f"{row['id']}: question or answer is empty")

    return problems


def import_review_csv():
    """
    Reads the reviewed CSV, validates it and writes the reviewed questions.

    Fail loud: if ANY row has a problem, nothing is written and every
    problem is printed, so a half-reviewed file never becomes the eval set.

    Input: none (reads REVIEW_CSV_PATH and GENERATED_PATH).
    Output: none (writes REVIEWED_PATH).
    """
    # Original records, by id, to keep the fields that are not in the CSV
    # (chunk_id, model_used, origin...).
    originals = {}
    for question in load_jsonl(GENERATED_PATH):
        originals[question["id"]] = question

    try:
        with open(REVIEW_CSV_PATH, encoding=CSV_ENCODING, newline="") as file:
            rows = list(csv.DictReader(file))
    except UnicodeDecodeError:
        print('The CSV is not UTF-8. In Excel use "Guardar como" -> "CSV UTF-8 (delimitado por comas)".')
        return

    all_problems = []
    for row in rows:
        all_problems.extend(validate_row(row))
    if len(rows) != len(originals):
        all_problems.append(f"CSV has {len(rows)} rows but there are {len(originals)} generated questions")

    if all_problems:
        print(f"{len(all_problems)} problems, nothing was written:")
        for problem in all_problems:
            print(f"  - {problem}")
        return

    reviewed = []
    decision_counts = {decision: 0 for decision in VALID_DECISIONS}
    for row in rows:
        decision = row["decision"].strip().lower()
        decision_counts[decision] += 1
        if decision == "descartar":
            continue

        # Start from the original record and overwrite what the review changed.
        record = dict(originals[row["id"]])
        record["question"] = row["question"].strip()
        record["answer"] = row["answer"].strip()
        for source in split_sources(row["extra_sources"]):
            if source not in record["sources"]:
                record["sources"].append(source)
        record["review"] = decision
        record["review_notes"] = row["notes"].strip()
        reviewed.append(record)

    with open(REVIEWED_PATH, "w", encoding="utf-8") as file:
        for record in reviewed:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Decisions: {decision_counts}")
    print(f"Saved {len(reviewed)} reviewed questions -> {REVIEWED_PATH}")


def main():
    """
    Runs "export" or "import" depending on the command-line argument.

    Input: sys.argv[1], "export" or "import".
    Output: none.
    """
    # sys.argv = the words typed after "python": ["eval/review_questions.py", "export"]
    if len(sys.argv) != 2 or sys.argv[1] not in ("export", "import"):
        print("Usage: uv run python eval/review_questions.py export|import")
        return

    if sys.argv[1] == "export":
        export_review_csv()
    else:
        import_review_csv()


if __name__ == "__main__":
    main()
