"""
relabel_incorrect.py — re-checks every answer the judge (v4) called "incorrecta".

Why: in the embeddings small-vs-large experiment the decision depended on the
number of WRONG answers, and the judge's "incorrecta" label had never been
validated (the human sample of validate_judge_human.py contained none). Reading
a few cases showed the judge calling true details "false". So every
"incorrecta" of the four v3 runs (small and large, 2 runs each) is relabeled:
    - BLIND: cases shuffled with a fixed seed; the model and the judge's
      verdict are not in the file the labeler reads (they go to a separate key).
    - WITH THE LAW AT HAND: the legal text of the expected sources AND of the
      sources the answer cites. The judge only sees the expected ones, so it
      cannot verify a true detail taken from another article.

Two steps:
    export:    the four graded.json -> CASES_PATH (blind cases to read) +
               KEY_PATH (case -> model, run, question id). Both temporary.
    summarize: LABELS_PATH (one label per case, written by the labeler) + the
               key -> correct/wrong totals per model after relabeling, and the
               adoption rule -> OUTPUT_PATH.

Labels: the same definitions as the judge v4 (see validate_judge_human.py).

The 2026-12-29 labels were written by Claude, not by a human (limits in
EXPERIMENTS.md). They are kept inside OUTPUT_PATH, case by case.

Usage (from the project root):
    uv run python eval/relabel_incorrect.py export
    (write LABELS_PATH: {"C01": ["correcta", "note"], ...})
    uv run python eval/relabel_incorrect.py summarize
"""

import argparse
import json
import random
import sys
from collections import Counter
from datetime import date
from pathlib import Path

# judge_answers.py is in this same folder; search.py is in retrieval/.
# Python only finds modules in the script's folder, so retrieval/ is added.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "retrieval"))

from judge_answers import load_source_texts  # noqa: E402
from search import INDEX_CHUNKS_PATH  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GENERATION_DIR = Path("eval/results/generation")
RUNS = {
    "small": ["rerank_prompt_v3", "rerank_prompt_v3_run2"],
    "large": ["rerank_large_prompt_v3", "rerank_large_prompt_v3_run2"],
}

# Temporary files (ignored by git): what the labeler reads, the hidden key,
# and the labels the labeler writes.
CASES_PATH = Path("eval/results/judge/relabel_cases.txt")
KEY_PATH = Path("eval/results/judge/relabel_key.json")
LABELS_PATH = Path("eval/results/judge/relabel_labels.json")

OUTPUT_PATH = Path("eval/results/judge/incorrect_relabel.json")

SEED = 42

# Adoption rule of the experiment, fixed before the second run: summing 2 runs,
# large needs correct >= small AND wrong <= small + MAX_EXTRA_WRONG.
MAX_EXTRA_WRONG = 2


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_results(folder):
    """
    Reads the judged answers of one run.

    Input:
        folder (str): e.g. "rerank_large_prompt_v3".
    Output:
        list[dict]: the "results" of its graded.json (one per question).
    Example:
        >>> len(load_results("rerank_prompt_v3"))
        102
    """
    with open(GENERATION_DIR / folder / "graded.json", encoding="utf-8") as file:
        return json.load(file)["results"]


def export_cases():
    """
    Writes the blind cases to read and the hidden key.

    Input: none (uses RUNS).
    Output: none (writes CASES_PATH and KEY_PATH, prints how many cases).
    """
    cases = []
    for model, folders in RUNS.items():
        for folder in folders:
            for result in load_results(folder):
                if result["verdict"] == "incorrecta":
                    cases.append({"model": model, "folder": folder, "record": result})

    # Shuffled so the order does not reveal the model (small cases first, etc.).
    random.Random(SEED).shuffle(cases)

    source_texts = load_source_texts(INDEX_CHUNKS_PATH)
    key = []
    blocks = []
    for number, case in enumerate(cases, start=1):
        record = case["record"]
        case_id = f"C{number:02d}"  # C01, C02, ...
        key.append({"case": case_id, "model": case["model"], "folder": case["folder"], "id": record["id"]})

        blocks.append(f"########## {case_id}")
        blocks.append(f"PREGUNTA: {record['question']}")
        blocks.append(f"REFERENCIA: {record['expected_answer']}")
        blocks.append(f"FUENTES ESPERADAS: {record['expected_sources']}")
        blocks.append(f"RESPUESTA: {record['answer']}")
        blocks.append(f"CITAS: {record['citations']}")
        # dict.fromkeys keeps the order and drops repeats (a source both expected and cited).
        for source in dict.fromkeys(record["expected_sources"] + record["citations"]):
            blocks.append(f"--- {source}:\n{source_texts.get(source, '(not found)')}")
        blocks.append("")

    CASES_PATH.write_text("\n".join(blocks), encoding="utf-8")
    KEY_PATH.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(cases)} cases -> {CASES_PATH} (key in {KEY_PATH})")


def count_correct(folders):
    """
    Counts the answers the judge called "correcta" in some runs.

    Input:
        folders (list[str]): run folders, e.g. RUNS["small"].
    Output:
        int: total "correcta" over those runs.
    Example:
        >>> count_correct(RUNS["small"])
        127
    """
    total = 0
    for folder in folders:
        for result in load_results(folder):
            if result["verdict"] == "correcta":
                total += 1
    return total


def summarize():
    """
    Joins the labels with the key and applies the adoption rule.

    Input: none (reads LABELS_PATH and KEY_PATH).
    Output: none (writes OUTPUT_PATH and prints the totals).
    """
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"{OUTPUT_PATH} already exists. Delete it on purpose to summarize again.")

    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    key = json.loads(KEY_PATH.read_text(encoding="utf-8"))

    cases = []
    new_labels = {"small": Counter(), "large": Counter()}
    for entry in key:
        label, note = labels[entry["case"]]
        new_labels[entry["model"]][label] += 1
        cases.append({**entry, "judge_label": "incorrecta", "new_label": label, "note": note})

    summary = {}
    for model in RUNS:
        summary[model] = {
            "new_labels": dict(new_labels[model]),
            # The judge's "correcta" stay (validated 19/20 by a human); the
            # relabeled "incorrecta" that turned out correct are added.
            "correct_after_relabel": count_correct(RUNS[model]) + new_labels[model]["correcta"],
            "wrong_after_relabel": new_labels[model]["incorrecta"],
        }

    adopted = (summary["large"]["correct_after_relabel"] >= summary["small"]["correct_after_relabel"]
               and summary["large"]["wrong_after_relabel"]
               <= summary["small"]["wrong_after_relabel"] + MAX_EXTRA_WRONG)
    confirmed = sum(1 for case in cases if case["new_label"] == "incorrecta")

    output = {
        "config": {"runs": RUNS, "seed": SEED, "labeler": "Claude (not a human)", "date": date.today().isoformat()},
        "adoption_rule": f"sum of 2 runs: large correct >= small AND large wrong <= small + {MAX_EXTRA_WRONG}",
        "judge_incorrecta_confirmed": {"confirmed": confirmed, "of": len(cases)},
        "summary": summary,
        "adopted": adopted,
        "cases": cases,
    }
    OUTPUT_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Judge 'incorrecta' confirmed: {confirmed}/{len(cases)}")
    for model in RUNS:
        print(f"  {model}: {summary[model]}")
    print(f"Adopted: {adopted}. Saved -> {OUTPUT_PATH}")


def main():
    """
    Runs one step: export or summarize.

    Input: none (reads the step from the command line).
    Output: none.
    """
    # argparse reads the step from the command line: "export" or "summarize".
    parser = argparse.ArgumentParser(description="Relabel the judge's 'incorrecta' verdicts blind.")
    parser.add_argument("step", choices=["export", "summarize"])
    if parser.parse_args().step == "export":
        export_cases()
    else:
        summarize()


if __name__ == "__main__":
    main()
