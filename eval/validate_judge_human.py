"""
validate_judge_human.py — checks the correctness judge (v4) against HUMAN labels.

Why: every "respuesta correcta" number (73.6% with rerank + prompt v3) comes
from an LLM judge. The first validation (judge/validation_claude.json) used labels
made by Claude, on the same 20 cases the judge v4 was designed with, so its
16/20 agreement is optimistic. This script repeats it properly:
    - NEW cases: the 20 question ids of judge/validation_claude.json are excluded.
    - RANDOM with a fixed seed: representative and reproducible.
    - BLIND: the CSV does not show the judge's label (no anchoring).
    - HUMAN: the project owner labels them.

Two steps:
    export:  generation/rerank_prompt_v3/graded.json -> eval/results/judge/human_labels.csv
             (20 answered questions, with an empty "human_label" column).
    compare: the filled CSV + the judge's verdicts -> agreement, confusion
             table, disagreements -> eval/results/judge/validation_human.json

Labels (the same definitions the judge v4 uses):
    incorrecta: the answer STATES something false (contradicts the reference,
                or applies a rule that does not fit the case).
    incompleta: nothing false, but it OMITS something of the reference that
                would change what the user must do.
    correcta:   nothing false and no such omission. Saying the same with other
                words, or adding a TRUE extra detail, is still correcta.

Usage (from the project root):
    uv run python eval/validate_judge_human.py export
    (fill human_label, and human_note if useful, in the CSV)
    uv run python eval/validate_judge_human.py compare
"""

import argparse
import csv
import json
import random
from datetime import date
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GRADED_PATH = Path("eval/results/generation/rerank_prompt_v3/graded.json")  # the adopted system
PREVIOUS_VALIDATION_PATH = Path("eval/results/judge/validation_claude.json")
CSV_PATH = Path("eval/results/judge/human_labels.csv")  # temporary (ignored by git)
OUTPUT_PATH = Path("eval/results/judge/validation_human.json")

SAMPLE_SIZE = 20
SEED = 42

JUDGE_LABELS = ["correcta", "incompleta", "incorrecta"]

# "utf-8-sig" writes an invisible mark (BOM) at the start of the file. Excel
# needs it to show accents correctly; without it "artículo" -> "artÃ­culo".
CSV_ENCODING = "utf-8-sig"

CSV_COLUMNS = [
    "id", "question", "expected_answer", "expected_sources",
    "assistant_answer", "human_label", "human_note",
]


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_graded_results(path):
    """
    Reads the per-question results of judge_answers.py.

    Input:
        path (Path): e.g. GRADED_PATH.
    Output:
        list[dict]: one record per question, with "verdict" and "judge_reasoning".
    Example:
        >>> len(load_graded_results(GRADED_PATH))
        102
    """
    with open(path, encoding="utf-8") as file:
        return json.load(file)["results"]


def previous_validation_ids(path):
    """
    The question ids already used to design and validate the judge.

    Input:
        path (Path): judge/validation_claude.json.
    Output:
        set[str]: e.g. {"gen-003", "hw-005", ...} (20 ids).
    Example:
        >>> "hw-005" in previous_validation_ids(PREVIOUS_VALIDATION_PATH)
        True
    """
    with open(path, encoding="utf-8") as file:
        # "labels" is a dict {question_id: label}; we only need the ids.
        return set(json.load(file)["labels"])


def pick_sample(results, excluded_ids, sample_size, seed):
    """
    Picks the cases to label: answered answerable questions, at random.

    Only the cases the LLM judge decided (correcta/incompleta/incorrecta).
    Abstentions are decided by code, so they need no validation.

    Input:
        results (list[dict]): output of load_graded_results().
        excluded_ids (set[str]): ids that must not be picked.
        sample_size (int), seed (int).
    Output:
        list[dict]: sample_size records, sorted by id.
    Example:
        >>> [r["id"] for r in pick_sample(results, excluded, 20, 42)][:2]
        ['gen-002', 'gen-009']
    """
    pool = []
    for record in results:
        if record["verdict"] in JUDGE_LABELS and record["id"] not in excluded_ids:
            pool.append(record)

    # Sort first: the same seed must give the same sample no matter the file order.
    pool.sort(key=lambda record: record["id"])
    # random.Random(seed): a generator of its own, not shared with other code.
    sample = random.Random(seed).sample(pool, sample_size)
    sample.sort(key=lambda record: record["id"])
    return sample


def format_answer(sentences):
    """
    Writes the assistant's answer as numbered sentences with their citations.

    Input:
        sentences (list[dict]): [{"text": ..., "citations": [...]}].
    Output:
        str: one line per sentence.
    Example:
        >>> format_answer([{"text": "Está exento.", "citations": ["LISR 93"]}])
        '1. Está exento. [LISR 93]'
    """
    lines = []
    for number, sentence in enumerate(sentences, start=1):
        citations = ", ".join(sentence["citations"])
        lines.append(f"{number}. {sentence['text']} [{citations}]")
    return "\n".join(lines)


def export_csv():
    """
    Writes the 20 cases to label into CSV_PATH (without the judge's label).

    Input:  none (uses the configuration above).
    Output: none (writes CSV_PATH; refuses to overwrite it, it may hold your labels).
    """
    if CSV_PATH.exists():
        raise FileExistsError(f"{CSV_PATH} already exists (it may have your labels). "
                              "Delete it on purpose to export again.")

    results = load_graded_results(GRADED_PATH)
    excluded = previous_validation_ids(PREVIOUS_VALIDATION_PATH)
    sample = pick_sample(results, excluded, SAMPLE_SIZE, SEED)

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    # newline="" is required by the csv module: it writes its own line endings.
    with open(CSV_PATH, "w", encoding=CSV_ENCODING, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for record in sample:
            writer.writerow({
                "id": record["id"],
                "question": record["question"],
                "expected_answer": record["expected_answer"],
                "expected_sources": ", ".join(record["expected_sources"]),
                "assistant_answer": format_answer(record["sentences"]),
                # Empty on purpose: the judge's verdict is NOT in this file (blind labeling).
                "human_label": "",
                "human_note": "",
            })

    print(f"{len(sample)} cases written -> {CSV_PATH}")
    print(f"Fill 'human_label' with one of: {', '.join(JUDGE_LABELS)}")


def read_human_labels(path):
    """
    Reads the filled CSV and checks every label is valid.

    Input:
        path (Path): CSV_PATH.
    Output:
        dict[str, dict]: {question_id: {"label": ..., "note": ...}}.
        Raises ValueError listing every row with a missing or unknown label.
    Example:
        >>> read_human_labels(CSV_PATH)["gen-002"]
        {'label': 'correcta', 'note': ''}
    """
    with open(path, encoding=CSV_ENCODING, newline="") as file:
        rows = list(csv.DictReader(file))

    labels = {}
    problems = []
    for row in rows:
        # .strip().lower(): accept " Correcta " typed by hand.
        label = row["human_label"].strip().lower()
        if label not in JUDGE_LABELS:
            problems.append(f"{row['id']}: {row['human_label']!r}")
        labels[row["id"]] = {"label": label, "note": row["human_note"].strip()}

    # Fail loud: a typo would otherwise count as a silent disagreement.
    if problems:
        raise ValueError(f"Missing or unknown human_label (use {JUDGE_LABELS}): {problems}")
    return labels


def confusion_table(pairs):
    """
    Counts how often each (judge label, human label) pair happens.

    Input:
        pairs (list[tuple[str, str]]): [(judge_label, human_label), ...].
    Output:
        dict[str, dict[str, int]]: table[judge][human] = count.
    Example:
        >>> confusion_table([("correcta", "correcta"), ("correcta", "incompleta")])["correcta"]
        {'correcta': 1, 'incompleta': 1, 'incorrecta': 0}
    """
    table = {}
    for judge_label in JUDGE_LABELS:
        table[judge_label] = {}
        for human_label in JUDGE_LABELS:
            table[judge_label][human_label] = 0
    for judge_label, human_label in pairs:
        table[judge_label][human_label] += 1
    return table


def compare():
    """
    Compares the human labels with the judge's verdicts and saves the result.

    Input:  none (reads CSV_PATH and GRADED_PATH).
    Output: none (writes OUTPUT_PATH, refuses to overwrite it, and prints a summary).
    """
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"{OUTPUT_PATH} already exists. Delete it on purpose to compare again.")

    human = read_human_labels(CSV_PATH)
    results = load_graded_results(GRADED_PATH)

    cases = []
    for record in results:
        if record["id"] in human:
            cases.append({
                "id": record["id"],
                "judge": record["verdict"],
                "human": human[record["id"]]["label"],
                "human_note": human[record["id"]]["note"],
                "judge_reasoning": record["judge_reasoning"],
            })

    agree = sum(1 for case in cases if case["judge"] == case["human"])
    table = confusion_table([(case["judge"], case["human"]) for case in cases])

    # The key question for the 73.6%: of the answers the judge called
    # "correcta", how many does the human also call "correcta"?
    judge_correct = table["correcta"]["correcta"] + table["correcta"]["incompleta"] + table["correcta"]["incorrecta"]
    judge_correct_confirmed = table["correcta"]["correcta"]

    output = {
        "labeled_by": "human (project owner), blind to the judge's label",
        "judge_version": "v4",
        "answers": str(GRADED_PATH),
        "selection": (f"{SAMPLE_SIZE} answered answerable questions at random (seed {SEED}), "
                      f"excluding the 20 ids of {PREVIOUS_VALIDATION_PATH.name}"),
        "date": date.today().isoformat(),
        "agreement": {"agree": agree, "of": len(cases)},
        "judge_correcta_confirmed_by_human": {"confirmed": judge_correct_confirmed, "of": judge_correct},
        "confusion_judge_rows_human_columns": table,
        "disagreements": [case for case in cases if case["judge"] != case["human"]],
        "cases": cases,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    print(f"Agreement: {agree}/{len(cases)}")
    print(f"Judge 'correcta' confirmed by human: {judge_correct_confirmed}/{judge_correct}")
    print("Confusion (rows = judge, columns = human):")
    for judge_label in JUDGE_LABELS:
        print(f"  {judge_label:<11} {table[judge_label]}")
    for case in output["disagreements"]:
        print(f"  {case['id']}: judge={case['judge']} human={case['human']} {case['human_note']}")
    print(f"Saved -> {OUTPUT_PATH}")


def main():
    """
    Runs one step: export or compare.

    Input: the step name on the command line.
    Output: none.
    """
    # argparse reads the step from the command line: "export" or "compare".
    parser = argparse.ArgumentParser(description="Validate the judge against human labels.")
    parser.add_argument("step", choices=["export", "compare"])
    step = parser.parse_args().step

    if step == "export":
        export_csv()
    else:
        compare()


if __name__ == "__main__":
    main()
