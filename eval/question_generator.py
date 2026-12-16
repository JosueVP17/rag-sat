"""
question_generator.py — Phase 2 (Eval set): generate one question from one chunk with an LLM.

This file only holds the reusable pieces (prompt + API call). Scripts that
use it:
    - compare_generators.py: compares two models on the same chunks.
    - (later) the script that generates the full eval set.

The generated question must sound like an ordinary person, NOT like the
law, so the eval does not hide the vocabulary gap ("¿cuánto me descuentan
de mi sueldo?" vs. "retención ... ingresos por salarios").
"""

import json
import re


# Instructions for the LLM. Written in Spanish because the questions must
# come out in Spanish. {source} and {text} are filled in by build_prompt().
PROMPT_TEMPLATE = """Eres un generador de preguntas para evaluar un asistente fiscal mexicano para personas físicas.

Lee el texto legal de abajo y escribe UNA pregunta con su respuesta, siguiendo estas reglas:
1. La pregunta la haría una persona común, sin conocimientos fiscales, sobre su propia situación.
2. Usa lenguaje cotidiano. NO copies frases del texto y evita términos técnicos
   (si el texto dice "enajenación", la persona diría "vender"; si dice "contribuyente", diría "yo").
3. La pregunta debe poder responderse usando SOLO este texto.
4. La pregunta debe ser AUTOCONTENIDA: quien la lea sin ver el texto debe entenderla.
   NO uses referencias como "esta opción", "este régimen", "estas reglas" o "este artículo";
   nombra el tema como lo diría una persona (por ejemplo "RESICO", "si rento un departamento").
5. La respuesta debe ser breve (1 o 2 oraciones) y basarse únicamente en el texto.

Responde solo con JSON, con este formato exacto:
{{"question": "...", "answer": "..."}}

Fuente: {source}
Texto:
{text}"""

# Words of 4+ letters are counted by word_overlap(); shorter ones ("de",
# "la", "que") appear everywhere and would distort the measure.
MIN_WORD_LENGTH = 4


def source_label(chunk):
    """
    Builds the human-readable source of a chunk: law + article, or RMF + rule.

    Input:
        chunk (dict): a chunk from chunks_laws.jsonl or chunks_rmf.jsonl.
    Output:
        str: e.g. "LISR 113-E" or "RMF 2.1.4".
    Example:
        >>> source_label({"document": "LISR", "article": "113-E"})
        'LISR 113-E'
        >>> source_label({"document": "RMF", "rule": "2.1.4"})
        'RMF 2.1.4'
    """
    # Law chunks have "article"; RMF chunks have "rule".
    if chunk["document"] == "RMF":
        return f"RMF {chunk['rule']}"
    return f"{chunk['document']} {chunk['article']}"


def build_prompt(chunk):
    """
    Fills the prompt template with one chunk.

    Input:
        chunk (dict): a chunk.
    Output:
        str: the full prompt to send to the LLM.
    Example:
        >>> build_prompt({"document": "LISR", "article": "93", "text": "Artículo 93. No se pagará..."})[:30]
        'Eres un generador de preguntas'
    """
    return PROMPT_TEMPLATE.format(source=source_label(chunk), text=chunk["text"])


def generate_question(client, model, chunk):
    """
    Asks the LLM for one question + answer about a chunk.

    Input:
        client (openai.OpenAI): API client (reads OPENAI_API_KEY).
        model (str): model name, e.g. "gpt-5.4-mini-2026-03-17".
        chunk (dict): the chunk the question must come from.
    Output:
        dict with keys:
            "question", "answer" (str): what the LLM wrote.
            "model_requested" (str): the name we asked for.
            "model_used" (str): the exact version the API says it used.
                Saved for reproducibility: an alias like "gpt-6-luna" can
                point to a different version in the future.
            "input_tokens", "output_tokens" (int): to compute the cost.
    Example:
        >>> result = generate_question(client, "gpt-5.4-mini-2026-03-17", chunk)
        >>> result["question"]
        '¿Si gano 20 mil al mes con mi negocio, qué porcentaje de impuesto pago?'
    """
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": build_prompt(chunk)}],
        # JSON mode: the API guarantees the reply is valid JSON.
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    parsed = json.loads(content)

    return {
        "question": parsed["question"],
        "answer": parsed["answer"],
        "model_requested": model,
        "model_used": response.model,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
    }


def words_of(text):
    """
    Splits a text into lowercase words of MIN_WORD_LENGTH or more letters.

    Input:
        text (str): any text.
    Output:
        set[str]: unique words.
    Example:
        >>> sorted(words_of("¿Cuánto pago si vendo mi casa?"))
        ['casa', 'cuánto', 'pago', 'vendo']
    """
    # \w+ = sequences of letters/digits; it includes accented letters.
    all_words = re.findall(r"\w+", text.lower())
    return {word for word in all_words if len(word) >= MIN_WORD_LENGTH}


def word_overlap(question, chunk_text):
    """
    Measures how much the question copies the chunk: the fraction of the
    question's words that also appear in the chunk. Lower is better for
    our eval (closer to how a real person talks).

    Input:
        question (str): the generated question.
        chunk_text (str): the chunk's text.
    Output:
        float: from 0.0 (no shared words) to 1.0 (every word is copied).
    Example:
        >>> word_overlap("¿Cuánto pago si vendo mi casa?", "La enajenación de casa habitación...")
        0.25
    """
    question_words = words_of(question)
    if not question_words:
        return 0.0
    shared = question_words & words_of(chunk_text)  # & = words in both sets
    return len(shared) / len(question_words)
