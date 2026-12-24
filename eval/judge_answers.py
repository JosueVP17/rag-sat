"""
judge_answers.py — Phase 3 (Baseline): grade the generated answers and compute the metrics.

Reads the answers saved by generation/generate_answers.py (it does NOT
generate anything), so the grading can change and run again while the
answers stay fixed.

Who grades what:
    Answerable, answered      -> the LLM judge reasons first, then labels:
                                 "correcta" / "incompleta" / "incorrecta".
    Answerable, abstained     -> no judge needed: "abstencion_falsa".
    Unanswerable, abstained   -> no judge needed: "abstencion_correcta".
    Unanswerable, answered    -> no judge needed: "respondio_sin_respuesta" (it
                                 answered something the corpus does not contain).

Metrics (the Phase 3 list):
    Respuesta correcta:   "correcta" / answerable questions (87). Main metric, end to end.
    Cita correcta:        of the answerable questions it ANSWERED, how many cite
                          at least one expected source.
    Citas fuera de contexto: citations that were not among the retrieved chunks.
    Abstención correcta:  unanswerable questions where it said "no sé" (of 15).
    Abstención falsa:     answerable questions where it said "no sé" (of 87).
    Latencia:             median and p95 of retrieval + generation, in seconds.
    Costo:                generation + judge, total and per question.

Method (--method): which answers to grade, one pair of files per method:
    embeddings (default): generated_answers.jsonl        -> generation_baseline.json
    rerank:               generated_answers_rerank.jsonl -> generation_rerank.json
The output has config + metrics + every verdict. The script refuses to
overwrite it: delete it on purpose to grade again.

Usage (from the project root, after generation/generate_answers.py):
    uv run python eval/judge_answers.py
    uv run python eval/judge_answers.py --method rerank
"""

import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# source_label() lives in retrieval/search.py. Python only finds modules in
# the folder of the script it runs (eval/), so we add retrieval/ to the list.
RETRIEVAL_DIR = Path(__file__).resolve().parent.parent / "retrieval"
sys.path.append(str(RETRIEVAL_DIR))

from search import INDEX_CHUNKS_PATH, source_label  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# method -> (answers to read, grades to write). Each method keeps its own
# files, so grading the reranker never overwrites the baseline.
PATHS = {
    "embeddings": (Path("eval/results/generated_answers.jsonl"), Path("eval/results/generation_baseline.json")),
    "rerank": (Path("eval/results/generated_answers_rerank.jsonl"), Path("eval/results/generation_rerank.json")),
}

# v1: the judge only saw the reference answer and returned a label. Agreed
#     with 14 of 20 hand checks: it called omissions "incorrecta" and punished
#     true details the reference (a summary) left out. -> generation_judge_v1.json
# v2: + the legal text of the expected sources. 13/20: its reason said one
#     thing and its label another. -> generation_judge_v2.json
# v3: the judge only lists false claims and omissions; a fixed rule in code
#     gives the label. 14/20: consistent labels, but it took "omissions" from
#     the legal text and wrote ["Ninguna"] instead of []. -> generation_judge_v3.json
# v4: the judge REASONS FIRST (answers two questions in order) and only then
#     writes the label, so the label is conditioned on the reasoning.
JUDGE_VERSION = "v4"

JUDGE_LABELS = ["correcta", "incompleta", "incorrecta"]

# A DIFFERENT model than the generator (gpt-6-luna), so it does not grade
# itself, and a DATED version, so the judge cannot change without notice.
JUDGE_MODEL = "gpt-5.4-mini-2026-03-17"

# USD per 1M tokens, same source as eval/compare_generators.py (2026-12-15).
JUDGE_PRICE_INPUT = 0.75
JUDGE_PRICE_OUTPUT = 4.50

JUDGE_PROMPT_TEMPLATE = """Eres un evaluador de un asistente fiscal mexicano.
Compara la RESPUESTA DEL ASISTENTE contra la RESPUESTA DE REFERENCIA.

La RESPUESTA DE REFERENCIA es la correcta y MANDA. Es un resumen: usa el TEXTO LEGAL
(al final) SOLO para comprobar si un detalle extra del asistente es verdadero. Si el
texto legal parece decir otra cosa que la referencia (por ejemplo, una regla de la
RMF que cambia lo que dice la ley), sigue la referencia.

Primero razona, respondiendo en este orden:
  1. ¿La respuesta del asistente AFIRMA algo falso? (contradice la referencia, el
     texto legal no lo respalda, o aplica una regla que no corresponde al caso).
     Decir lo mismo con otras palabras (término legal en vez de coloquial) NO es falso.
     Un detalle extra que el texto legal respalda NO es falso.
  2. Si no hay nada falso: ¿OMITE algo de la REFERENCIA (no del texto legal) que
     cambiaría lo que el usuario debe hacer?

Después elige la etiqueta según tu razonamiento:
  - "incorrecta" si en el paso 1 encontraste algo falso.
  - "incompleta" si no hay nada falso, pero en el paso 2 encontraste una omisión.
  - "correcta" si no hay nada falso ni omisiones.

Responde solo con JSON, con este formato exacto (el razonamiento va PRIMERO):
{{"reasoning": "paso 1: ... paso 2: ...", "label": "correcta"}}

PREGUNTA:
{question}

RESPUESTA DE REFERENCIA:
{expected_answer}

RESPUESTA DEL ASISTENTE:
{answer}

TEXTO LEGAL DE LAS FUENTES ESPERADAS:
{source_texts}"""


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_answers(path):
    """
    Reads the generated answers.

    Input:
        path (Path): e.g. Path("eval/results/generated_answers.jsonl").
    Output:
        list[dict]: one record per question, as generate_answers.py saved it.
    Example:
        >>> len(load_answers(Path("eval/results/generated_answers.jsonl")))
        102
    """
    records = []
    with open(path, encoding="utf-8") as file:
        for raw_record in file:
            records.append(json.loads(raw_record))
    return records


def load_source_texts(path):
    """
    Builds the full legal text of every source, joining the parts of long
    articles (LISR-93-0, LISR-93-1, ...) in file order.

    Input:
        path (Path): the index's chunks.jsonl (all laws + RMF).
    Output:
        dict[str, str]: source label -> full text, e.g. {"LISR 93": "Artículo 93.- ...", ...}.
    Example:
        >>> load_source_texts(INDEX_CHUNKS_PATH)["LISR 117"][:12]
        'Artículo 117'
    """
    source_texts = {}
    with open(path, encoding="utf-8") as file:
        for raw_record in file:
            chunk = json.loads(raw_record)
            label = source_label(chunk)
            if label in source_texts:
                source_texts[label] += "\n" + chunk["text"]
            else:
                source_texts[label] = chunk["text"]
    return source_texts


def judge_answer(client, record, source_texts):
    """
    Asks the judge LLM to reason about one answer and then label it,
    comparing it with the reference answer and the legal text of the
    expected sources.

    Input:
        client (openai.OpenAI): API client.
        record (dict): one generated answer (needs "question", "expected_answer",
            "answer", "expected_sources").
        source_texts (dict[str, str]): source label -> full legal text (see load_source_texts).
    Output:
        dict with keys:
            "label" (str): one of JUDGE_LABELS.
            "reasoning" (str): the judge's two steps, written before the label.
            "model_used" (str), "input_tokens", "output_tokens" (int).
    Example:
        >>> judge_answer(client, record, source_texts)["label"]
        'incompleta'
    """
    # One block per expected source, with its label, like the generator's context.
    blocks = []
    for source in record["expected_sources"]:
        blocks.append(f"[{source}]\n{source_texts[source]}")

    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=record["question"],
        expected_answer=record["expected_answer"],
        answer=record["answer"],
        source_texts="\n\n".join(blocks),
    )
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        # JSON mode: the API guarantees the reply is valid JSON.
        response_format={"type": "json_object"},
    )
    parsed = json.loads(response.choices[0].message.content)

    # Fail loud: a label outside the list would silently count as "not correct".
    if parsed.get("label") not in JUDGE_LABELS:
        raise ValueError(f"Judge returned an unknown label for {record['id']}: {parsed}")

    return {
        "label": parsed["label"],
        "reasoning": parsed.get("reasoning", ""),
        "model_used": response.model,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
    }


def judge_cost_usd(input_tokens, output_tokens):
    """
    Computes the cost of one judge call.

    Input:
        input_tokens, output_tokens (int).
    Output:
        float: cost in USD.
    Example:
        >>> judge_cost_usd(1_000_000, 0)
        0.75
    """
    return (input_tokens * JUDGE_PRICE_INPUT + output_tokens * JUDGE_PRICE_OUTPUT) / 1_000_000


def retrieved_sources(record):
    """
    The sources of the top-k chunks that the generator saw.

    Input:
        record (dict): one generated answer.
    Output:
        list[str]: e.g. ["LISR 93", "RMF 3.11.1", ...].
    Example:
        >>> retrieved_sources({"retrieved": [{"source": "LISR 93"}]})
        ['LISR 93']
    """
    sources = []
    for item in record["retrieved"]:
        sources.append(item["source"])
    return sources


def grade(client, record, source_texts):
    """
    Gives one record its verdict: the judge for answered answerable
    questions, simple rules for the rest (see the module docstring).

    Input:
        client (openai.OpenAI): API client (only used if the judge is needed).
        record (dict): one generated answer.
        source_texts (dict[str, str]): source label -> full legal text.
    Output:
        dict with keys:
            "verdict" (str): "correcta", "incompleta", "incorrecta",
                "abstencion_falsa", "abstencion_correcta" or "respondio_sin_respuesta".
            "judge_reasoning" (str or None), "judge_model_used" (str or None).
            "judge_cost_usd" (float): 0.0 when the judge was not called.
    Example:
        >>> grade(client, {"answerable": False, "abstained": True, ...}, source_texts)["verdict"]
        'abstencion_correcta'
    """
    verdict = {"judge_reasoning": None, "judge_model_used": None, "judge_cost_usd": 0.0}

    if not record["answerable"]:
        if record["abstained"]:
            verdict["verdict"] = "abstencion_correcta"
        else:
            verdict["verdict"] = "respondio_sin_respuesta"
        return verdict

    if record["abstained"]:
        verdict["verdict"] = "abstencion_falsa"
        return verdict

    judged = judge_answer(client, record, source_texts)
    verdict["verdict"] = judged["label"]
    verdict["judge_reasoning"] = judged["reasoning"]
    verdict["judge_model_used"] = judged["model_used"]
    verdict["judge_cost_usd"] = judge_cost_usd(judged["input_tokens"], judged["output_tokens"])
    return verdict


def percentile(values, fraction):
    """
    Simple percentile: the value below which `fraction` of the values fall.

    Input:
        values (list[float]): e.g. latencies.
        fraction (float): 0.95 for p95.
    Output:
        float: a value from the list.
    Example:
        >>> percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.95)
        10
    """
    ordered = sorted(values)
    # Position of the value at `fraction` of the list; min() keeps it inside
    # the list when fraction is close to 1.
    position = min(int(fraction * len(ordered)), len(ordered) - 1)
    return ordered[position]


def ratio(part, total):
    """
    part / total as a rounded percentage.

    Input:
        part, total (int).
    Output:
        float or None: e.g. 63.2. None if total is 0: "no questions to
        measure" must not look like "0% correct".
    Example:
        >>> ratio(55, 87)
        63.2
    """
    if total == 0:
        return None
    return round(100 * part / total, 1)


def summarize(results):
    """
    Computes the generation metrics for a group of graded records.

    Input:
        results (list[dict]): graded records (generated answer + verdict).
    Output:
        dict: counts and percentages (see the module docstring).
    Example:
        >>> summarize(results)["answer_correct_pct"]
        48.3
    """
    answerable = [result for result in results if result["answerable"]]
    unanswerable = [result for result in results if not result["answerable"]]
    answered = [result for result in answerable if not result["abstained"]]

    # Count each verdict among the answerable questions.
    verdict_counts = {}
    for name in ["correcta", "incompleta", "incorrecta", "abstencion_falsa"]:
        verdict_counts[name] = sum(1 for result in answerable if result["verdict"] == name)

    # Cita correcta: at least one citation is an expected source.
    citation_hits = 0
    for result in answered:
        if any(citation in result["expected_sources"] for citation in result["citations"]):
            citation_hits += 1

    # Citations the LLM made up (not among the chunks it was given).
    citations_outside_context = 0
    for result in results:
        for citation in result["citations"]:
            if citation not in retrieved_sources(result):
                citations_outside_context += 1

    correct_abstentions = sum(1 for result in unanswerable if result["abstained"])

    return {
        "answerable": len(answerable),
        "answered": len(answered),
        "unanswerable": len(unanswerable),
        "verdicts": verdict_counts,
        "answer_correct_pct": ratio(verdict_counts["correcta"], len(answerable)),
        "citation_correct_pct": ratio(citation_hits, len(answered)),
        "citations_outside_context": citations_outside_context,
        "abstention_correct_pct": ratio(correct_abstentions, len(unanswerable)),
        "abstention_false_pct": ratio(verdict_counts["abstencion_falsa"], len(answerable)),
    }


def main():
    """
    Grades every answer, prints the metrics and saves everything.

    Input: none (uses the configuration above).
    Output: none (writes the method's output file in PATHS).
    """
    # argparse reads options from the command line: --method rerank.
    parser = argparse.ArgumentParser(description="Grade the generated answers.")
    parser.add_argument("--method", choices=["embeddings", "rerank"], default="embeddings")
    method = parser.parse_args().method
    answers_path, output_path = PATHS[method]

    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists. Delete it on purpose to grade again.")

    records = load_answers(answers_path)
    source_texts = load_source_texts(INDEX_CHUNKS_PATH)
    load_dotenv()
    client = OpenAI()

    results = []
    for record in records:
        verdict = grade(client, record, source_texts)
        # {**a, **b}: a new dict with the keys of a and then the keys of b.
        results.append({**record, **verdict})
        print(f"  {record['id']}: {verdict['verdict']}")

    # Metrics overall and by origin. Unanswerable questions are all
    # handwritten, so "generated" gets None for abstention correct.
    metrics = {"overall": summarize(results)}
    for origin in ["generated", "handwritten"]:
        origin_results = [result for result in results if result["origin"] == origin]
        metrics[origin] = summarize(origin_results)

    latencies = [result["latency_seconds"] for result in results]
    # "cost_usd" of each answer = generation + reranker (if the method has one).
    generation_cost = sum(result["cost_usd"] for result in results)
    judge_cost = sum(result["judge_cost_usd"] for result in results)
    metrics["latency_seconds"] = {
        "median": round(statistics.median(latencies), 2),
        "p95": round(percentile(latencies, 0.95), 2),
    }
    metrics["cost_usd"] = {
        "generation_total": round(generation_cost, 4),
        "generation_per_question": round(generation_cost / len(results), 6),
        "judge_total": round(judge_cost, 4),
    }

    # The suspicious ones: answered although no expected source was retrieved.
    answered_without_source = []
    for result in results:
        if result["answerable"] and not result["abstained"]:
            if not any(source in retrieved_sources(result) for source in result["expected_sources"]):
                answered_without_source.append({"id": result["id"], "verdict": result["verdict"]})

    output = {
        "config": {
            "method": method,
            "answers_file": str(answers_path),
            "generator_model": results[0]["model_requested"],
            "judge_model": JUDGE_MODEL,
            "judge_version": JUDGE_VERSION,
            "date": date.today().isoformat(),
        },
        "metrics": metrics,
        "answered_without_source": answered_without_source,
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    print("\n=== Metrics")
    for group in ["overall", "generated", "handwritten"]:
        group_metrics = metrics[group]
        print(f"  {group}: correcta {group_metrics['answer_correct_pct']}% "
              f"| cita {group_metrics['citation_correct_pct']}% "
              f"| abst. falsa {group_metrics['abstention_false_pct']}% "
              f"| verdicts {group_metrics['verdicts']}")
    print(f"  abstención correcta: {metrics['overall']['abstention_correct_pct']}% "
          f"| citas fuera de contexto: {metrics['overall']['citations_outside_context']}")
    print(f"  latencia: {metrics['latency_seconds']} | costo: {metrics['cost_usd']}")
    print(f"  respondió sin la fuente correcta: {answered_without_source}")
    print(f"\nSaved -> {output_path}")


if __name__ == "__main__":
    main()
