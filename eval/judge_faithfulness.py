"""
judge_faithfulness.py — Phase 5: is every sentence backed by the chunks it cites?

Faithfulness is NOT correctness:
    correctness (judge_answers.py):    does the answer match the REFERENCE answer?
    faithfulness (this script):        is every sentence backed by the chunks the
                                       LLM SAW and CITED? A true sentence that is
                                       not in its cited chunks came from the LLM's
                                       memory: the user cannot verify it.

For every answered question (abstentions have nothing to check), ONE judge
call gets the numbered sentences with their citations + the text of the
cited chunks, and returns per sentence (reasoning first, then the verdict):
    "respaldada":     the cited chunks say it.
    "no_respaldada":  they do not say it (or it has data but no citation).
    "sin_dato":       a connector with no data ("Hay dos casos:"); not counted.

Metrics:
    Oraciones respaldadas: "respaldada" / ("respaldada" + "no_respaldada").
    Respuestas 100% fieles: answered questions with no "no_respaldada" sentence.
    Diagnostic: if graded.json (correctness judge) exists next to the answers, the answers
    graded "incorrecta" that are 100% faithful. Those are likely errors of the
    correctness judge (it punishes true details the reference leaves out).

Input (--answers): an answers file with "sentences" (prompt v2 or later).
Output: faithfulness.json in the SAME folder as the answers file,
    e.g. eval/results/generation/rerank_prompt_v3/faithfulness.json. Refuses to overwrite.

Usage (from the project root, after generation/generate_answers.py):
    uv run python eval/judge_faithfulness.py --answers eval/results/generation/rerank_prompt_v3/answers.jsonl
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# INDEX_CHUNKS_PATH lives in retrieval/search.py. Python only finds modules in
# the folder of the script it runs (eval/), so we add retrieval/ to the list.
RETRIEVAL_DIR = Path(__file__).resolve().parent.parent / "retrieval"
sys.path.append(str(RETRIEVAL_DIR))

from search import INDEX_CHUNKS_PATH  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Same judge model as judge_answers.py: different from the generator and dated.
JUDGE_MODEL = "gpt-5.4-mini-2026-03-17"
JUDGE_PRICE_INPUT = 0.75   # USD per 1M tokens, checked 2026-12-15
JUDGE_PRICE_OUTPUT = 4.50

VERDICTS = ["respaldada", "no_respaldada", "sin_dato"]

FAITHFULNESS_PROMPT_TEMPLATE = """Eres un verificador de citas de un asistente fiscal mexicano.
Abajo están las ORACIONES de una respuesta, cada una con las etiquetas que cita, y el
TEXTO de esos fragmentos citados. Revisa cada oración SOLO contra el texto de los
fragmentos que ella misma cita. No uses tu conocimiento propio: aunque una oración
sea verdadera, si sus fragmentos citados no lo dicen, NO está respaldada.

Para cada oración, primero razona en una oración y luego elige el veredicto:
- "respaldada": los fragmentos que cita lo dicen (con las mismas u otras palabras).
- "no_respaldada": sus fragmentos no lo dicen, lo contradicen, o la oración tiene un
  dato (cifra, plazo, tasa, condición o regla) y no cita ningún fragmento.
- "sin_dato": es solo un conector sin datos (por ejemplo "Hay dos casos:").

Responde solo con JSON, con este formato exacto, una entrada por oración y en orden
(el razonamiento va ANTES del veredicto):
{{"sentences": [{{"number": 1, "reasoning": "...", "verdict": "respaldada"}}]}}

ORACIONES:
{sentences}

TEXTO DE LOS FRAGMENTOS CITADOS:
{fragments}"""


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_jsonl(path):
    """
    Reads a JSONL file (one JSON object per line).

    Input:
        path (Path): e.g. Path("eval/results/generation/rerank_prompt_v3/answers.jsonl").
    Output:
        list[dict]: one dict per line.
    Example:
        >>> len(load_jsonl(Path("eval/results/generation/rerank_prompt_v3/answers.jsonl")))
        102
    """
    records = []
    with open(path, encoding="utf-8") as file:
        for raw_record in file:
            records.append(json.loads(raw_record))
    return records


def load_chunk_texts(path):
    """
    Maps every chunk_id to its text, to rebuild exactly what the generator saw.

    Input:
        path (Path): the index's chunks.jsonl.
    Output:
        dict[str, str]: e.g. {"LISR-93-0": "Artículo 93. ...", ...}.
    Example:
        >>> load_chunk_texts(INDEX_CHUNKS_PATH)["LISR-117-0"][:12]
        'Artículo 117'
    """
    chunk_texts = {}
    for chunk in load_jsonl(path):
        chunk_texts[chunk["chunk_id"]] = chunk["text"]
    return chunk_texts


def cited_fragments(record, chunk_texts):
    """
    The text of the retrieved chunks that the answer cites.

    Only RETRIEVED chunks count: they are what the generator read. If a long
    article had two parts retrieved, both go in.

    Input:
        record (dict): one answer (needs "retrieved" and "citations").
        chunk_texts (dict[str, str]): output of load_chunk_texts().
    Output:
        str: "[LISR 93]\\n<text>\\n\\n[RMF 3.11.1]\\n<text>", or "" if nothing is cited.
    Example:
        >>> cited_fragments({"citations": ["LISR 93"], "retrieved": [{"chunk_id": "LISR-93-0", "source": "LISR 93"}]}, chunk_texts)[:10]
        '[LISR 93]\\n'
    """
    blocks = []
    for item in record["retrieved"]:
        if item["source"] in record["citations"]:
            blocks.append(f"[{item['source']}]\n{chunk_texts[item['chunk_id']]}")
    return "\n\n".join(blocks)


def format_sentences(sentences):
    """
    Numbers the sentences with their citations for the judge.

    Input:
        sentences (list[dict]): [{"text", "citations"}].
    Output:
        str: one line per sentence, numbered from 1.
    Example:
        >>> print(format_sentences([{"text": "Está exenta.", "citations": ["LISR 93"]}]))
        1. Está exenta. (cita: LISR 93)
    """
    lines = []
    for number, sentence in enumerate(sentences, start=1):
        if sentence["citations"]:
            cited = ", ".join(sentence["citations"])
        else:
            cited = "ninguna"
        lines.append(f"{number}. {sentence['text']} (cita: {cited})")
    return "\n".join(lines)


def check_verdicts(parsed, number_of_sentences, record_id):
    """
    Fails loud unless the judge returned exactly one valid verdict per sentence, in order.

    Input:
        parsed (dict): the judge's JSON.
        number_of_sentences (int): how many sentences it was shown.
        record_id (str): for the error message.
    Output:
        list[dict]: the judge's entries ({"number", "reasoning", "verdict"}).
    Example:
        >>> check_verdicts({"sentences": [{"number": 1, "reasoning": "...", "verdict": "respaldada"}]}, 1, "gen-001")[0]["verdict"]
        'respaldada'
    """
    entries = parsed.get("sentences")
    if not isinstance(entries, list) or len(entries) != number_of_sentences:
        raise ValueError(f"{record_id}: expected {number_of_sentences} verdicts, got {entries}")
    for position, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or entry.get("number") != position:
            raise ValueError(f"{record_id}: verdict {position} is missing or out of order: {entry}")
        if entry.get("verdict") not in VERDICTS:
            raise ValueError(f"{record_id}: unknown verdict in {entry}")
    return entries


def judge_record(client, record, chunk_texts):
    """
    One judge call: a verdict for every sentence of one answer.

    Input:
        client (openai.OpenAI): API client.
        record (dict): one answered question (has "sentences").
        chunk_texts (dict[str, str]): output of load_chunk_texts().
    Output:
        dict with keys:
            "sentence_verdicts" (list[dict]): {"text", "citations", "reasoning", "verdict"}.
            "fully_faithful" (bool): no sentence is "no_respaldada".
            "cost_usd" (float), "model_used" (str).
    Example:
        >>> judge_record(client, record, chunk_texts)["fully_faithful"]
        True
    """
    fragments = cited_fragments(record, chunk_texts)
    prompt = FAITHFULNESS_PROMPT_TEMPLATE.format(
        sentences=format_sentences(record["sentences"]),
        # Without citations there is nothing to check against: say it explicitly.
        fragments=fragments if fragments else "(la respuesta no cita ningún fragmento)",
    )
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        # JSON mode: the API guarantees the reply is valid JSON.
        response_format={"type": "json_object"},
    )
    parsed = json.loads(response.choices[0].message.content)
    entries = check_verdicts(parsed, len(record["sentences"]), record["id"])

    sentence_verdicts = []
    for sentence, entry in zip(record["sentences"], entries):
        sentence_verdicts.append({
            "text": sentence["text"],
            "citations": sentence["citations"],
            "reasoning": entry.get("reasoning", ""),
            "verdict": entry["verdict"],
        })

    fully_faithful = True
    for verdict in sentence_verdicts:
        if verdict["verdict"] == "no_respaldada":
            fully_faithful = False

    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    return {
        "sentence_verdicts": sentence_verdicts,
        "fully_faithful": fully_faithful,
        "cost_usd": (input_tokens * JUDGE_PRICE_INPUT + output_tokens * JUDGE_PRICE_OUTPUT) / 1_000_000,
        "model_used": response.model,
    }


def ratio(part, total):
    """
    part / total as a rounded percentage; None if total is 0.

    Input:
        part, total (int).
    Output:
        float or None: e.g. 91.4.
    Example:
        >>> ratio(32, 35)
        91.4
    """
    if total == 0:
        return None
    return round(100 * part / total, 1)


def main():
    """
    Checks the faithfulness of every answered question and saves the results.

    Input: none (uses --answers).
    Output: none (writes faithfulness.json next to the answers file and prints the metrics).
    """
    # argparse reads options from the command line: --answers <file>.
    parser = argparse.ArgumentParser(description="Check that every sentence is backed by its citations.")
    parser.add_argument("--answers", required=True, help="e.g. eval/results/generation/rerank_prompt_v3/answers.jsonl")
    answers_path = Path(parser.parse_args().answers)
    # .parent = the folder of the answers file: answers, grades and faithfulness
    # of one configuration live together (e.g. generation/rerank_prompt_v3/).
    output_path = answers_path.parent / "faithfulness.json"
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists. Delete it on purpose to check again.")

    records = load_jsonl(answers_path)
    if "sentences" not in records[0]:
        raise ValueError(f"{answers_path} has no 'sentences': use answers from prompt v2 or later.")
    chunk_texts = load_chunk_texts(INDEX_CHUNKS_PATH)

    load_dotenv()
    client = OpenAI()

    results = []
    for record in records:
        if record["abstained"]:
            continue  # an abstention has no claims to check
        judged = judge_record(client, record, chunk_texts)
        results.append({"id": record["id"], "origin": record["origin"],
                        "answerable": record["answerable"], **judged})
        print(f"  {record['id']}: fully_faithful={judged['fully_faithful']}")

    # Count sentence verdicts ("sin_dato" connectors are not counted).
    supported = 0
    unsupported = 0
    for result in results:
        for verdict in result["sentence_verdicts"]:
            if verdict["verdict"] == "respaldada":
                supported += 1
            elif verdict["verdict"] == "no_respaldada":
                unsupported += 1
    fully_faithful_answers = sum(1 for result in results if result["fully_faithful"])

    metrics = {
        "answered": len(results),
        "sentences_checked": supported + unsupported,
        "sentences_supported_pct": ratio(supported, supported + unsupported),
        "answers_fully_faithful_pct": ratio(fully_faithful_answers, len(results)),
        "judge_cost_usd": round(sum(result["cost_usd"] for result in results), 4),
    }

    # Diagnostic: "incorrecta" (correctness judge) but 100% faithful.
    graded_path = answers_path.parent / "graded.json"
    incorrect_but_faithful = None
    if graded_path.exists():
        with open(graded_path, encoding="utf-8") as file:
            graded = json.load(file)
        verdict_by_id = {}
        for graded_result in graded["results"]:
            verdict_by_id[graded_result["id"]] = graded_result["verdict"]
        incorrect_but_faithful = []
        for result in results:
            if verdict_by_id.get(result["id"]) == "incorrecta" and result["fully_faithful"]:
                incorrect_but_faithful.append(result["id"])
        metrics["incorrect_total"] = sum(1 for verdict in verdict_by_id.values() if verdict == "incorrecta")
        metrics["incorrect_but_fully_faithful"] = len(incorrect_but_faithful)

    output = {
        "config": {"answers_file": str(answers_path), "judge_model": JUDGE_MODEL,
                   "date": date.today().isoformat()},
        "metrics": metrics,
        "incorrect_but_fully_faithful": incorrect_but_faithful,
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    print(f"\n=== Faithfulness: {metrics}")
    print(f"  incorrecta pero 100% fiel: {incorrect_but_faithful}")
    print(f"Saved -> {output_path}")


if __name__ == "__main__":
    main()
