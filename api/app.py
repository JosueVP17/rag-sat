"""
app.py — Phase 6: the RAG as an HTTP API (FastAPI).

Endpoints:
    POST /ask   {"question": "..."}  ->  sentences with citations, abstained,
                                         the text of the cited sources, latency.
    GET /       the UI page (api/static/index.html), which calls POST /ask.
    /static/... the UI files (app.js).
FastAPI also serves, with no extra code:
    GET /docs   interactive documentation (try the endpoint from the browser).

How it fits:
    - At startup (lifespan) the index and the OpenAI client are created ONCE.
    - Every request calls answer_question() from generation/pipeline.py, the
      same function the eval measures (73.6% correct with prompt v3 + rerank).
    - The input and output shapes (the "contract") are Pydantic models: FastAPI
      validates them and answers 422 to an invalid request by itself.
    - A global daily cap (DAILY_QUESTION_LIMIT, default 300) protects the OpenAI
      budget on a public URL: past it, POST /ask answers 429 until the next day (UTC).

Usage (from the project root, because the index paths are relative to it):
    uv run uvicorn api.app:app --port 8000
    then open http://127.0.0.1:8000/docs
"""

import os
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

# pipeline.py lives in generation/, a different folder. We add it to the list
# of folders where Python looks for imports (pipeline.py then adds retrieval/).
GENERATION_DIR = Path(__file__).resolve().parent.parent / "generation"
sys.path.append(str(GENERATION_DIR))

from pipeline import answer_question  # noqa: E402
from search import load_index, source_label  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# The longest eval question has 345 characters (median 110). 1000 leaves room
# for real questions and caps the cost of one request (characters = tokens = money).
MAX_QUESTION_CHARS = 1000

# The UI files (index.html, app.js). One service serves the API AND the page:
# one container, one deploy.
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Things created once at startup and shared by every request. A plain dict
# filled by lifespan() below; requests only read it.
resources = {}

# Global cap of paid questions per day (all users together). One question costs
# ~$0.0018, so 300/day is at most ~$0.54/day. It can be changed without touching
# the code with an environment variable (e.g. DAILY_QUESTION_LIMIT=0 to test the 429).
DAILY_QUESTION_LIMIT = int(os.environ.get("DAILY_QUESTION_LIMIT", "300"))

# Today's counter: {"day": "2026-12-26", "count": 41}. In memory, so a server
# restart resets it; the hard safety net is the budget limit in the OpenAI dashboard.
question_counter = {"day": None, "count": 0}

# FastAPI runs plain "def" endpoints in several threads AT THE SAME TIME. Without
# a lock, two requests could both read count=299, both pass, and both write 300
# (a "race condition"). The lock lets only one thread check-and-add at a time.
question_counter_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Contract: the shapes of the request and the response (Pydantic models)
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    """
    What the client sends to POST /ask.

    Example:
        {"question": "¿El aguinaldo paga ISR?"}
    """
    # str_strip_whitespace: removes spaces at both ends BEFORE validating,
    # so "   " becomes "" and fails min_length=1 (422).
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class Sentence(BaseModel):
    """
    One sentence of the answer and the labels of the sources that back it.

    Example:
        {"text": "El aguinaldo está exento hasta 30 UMA.", "citations": ["LISR 93"]}
    """
    text: str
    citations: list[str]


class Source(BaseModel):
    """
    A cited source and its legal text, so the UI can show it next to the answer.

    text is None if the LLM cited a label that was NOT among the chunks it read
    (it should never happen; the UI can flag it instead of hiding it).

    Example:
        {"label": "LISR 93", "text": "Artículo 93. No se pagará el impuesto..."}
    """
    label: str
    text: str | None


class AskResponse(BaseModel):
    """
    What POST /ask returns.

    Example:
        {"sentences": [{"text": "...", "citations": ["LISR 93"]}],
         "abstained": false,
         "sources": [{"label": "LISR 93", "text": "Artículo 93. ..."}],
         "latency_seconds": 7.4}
    """
    sentences: list[Sentence]
    abstained: bool
    sources: list[Source]
    latency_seconds: float


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def cited_sources(citations, top_chunks):
    """
    Finds the legal text of every cited label among the chunks the LLM read.

    A long article is split into several chunks with the SAME label, so the
    text of all its retrieved parts is joined, in retrieval order.

    Input:
        citations (list[str]): e.g. ["LISR 93", "RMF 3.11.1"].
        top_chunks (list[tuple[dict, float]]): the chunks the LLM read.
    Output:
        list[dict]: [{"label": ..., "text": ... or None}], one per citation, same order.
    Example:
        >>> cited_sources(["LISR 93"], [({"document": "LISR", "article": "93", "text": "Artículo 93. ..."}, 0.6)])
        [{'label': 'LISR 93', 'text': 'Artículo 93. ...'}]
    """
    sources = []
    for label in citations:
        texts = []
        for chunk, score in top_chunks:
            if source_label(chunk) == label:
                texts.append(chunk["text"])
        if texts:
            sources.append({"label": label, "text": "\n\n".join(texts)})
        else:
            sources.append({"label": label, "text": None})
    return sources


def take_daily_slot():
    """
    Reserves one of today's paid questions, if any is left.

    The slot is taken BEFORE calling OpenAI: a question that fails halfway
    already spent money, so it counts too. The day changes at midnight UTC.

    Input:  none (uses question_counter and DAILY_QUESTION_LIMIT).
    Output: bool: True if the question may run, False if today's cap is used up.
    Example:
        >>> DAILY_QUESTION_LIMIT, question_counter
        (300, {'day': '2026-12-26', 'count': 299})
        >>> take_daily_slot(), take_daily_slot()
        (True, False)
    """
    today = datetime.now(timezone.utc).date().isoformat()  # e.g. "2026-12-26"

    # "with lock": only one thread at a time runs this block; the others wait.
    with question_counter_lock:
        if question_counter["day"] != today:
            # First question of a new day: start counting from zero.
            question_counter["day"] = today
            question_counter["count"] = 0

        if question_counter["count"] >= DAILY_QUESTION_LIMIT:
            return False

        question_counter["count"] += 1
        return True


@asynccontextmanager
async def lifespan(app):
    """
    Code that runs when the server starts (before yield) and stops (after yield).

    Input:
        app (FastAPI): the application (FastAPI passes it in).
    Output:
        none; fills the `resources` dict.
    Example:
        Starting uvicorn prints "Index loaded: 1860 chunks" once, not per request.
    """
    # Reads OPENAI_API_KEY from .env if it exists. In Docker/deploy the variable
    # comes from the environment instead, and load_dotenv() does not override it.
    load_dotenv()
    matrix, chunks, index_info = load_index()
    resources["matrix"] = matrix
    resources["chunks"] = chunks
    resources["index_info"] = index_info
    # One client for the whole server: it keeps the HTTP connections to OpenAI
    # open and reuses them (each question makes 3 calls).
    resources["client"] = OpenAI()
    print(f"Index loaded: {len(chunks)} chunks")
    yield
    resources.clear()


app = FastAPI(title="RAG fiscal personas físicas", lifespan=lifespan)

# Every file in api/static/ is served as is under /static/ (e.g. /static/app.js).
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def home():
    """
    Serves the UI page.

    Input:  none.
    Output: FileResponse: api/static/index.html.
    Example:
        GET / -> the page with the question box.
    """
    return FileResponse(STATIC_DIR / "index.html")


# A plain "def" (not "async def") on purpose: the OpenAI client used inside is
# synchronous (it waits for each call). FastAPI runs plain "def" endpoints in a
# separate thread, so a slow request does not freeze the whole server.
@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """
    Answers one tax question with the adopted pipeline (rerank + prompt v3).

    Input:
        request (AskRequest): already validated by FastAPI (else 422 before this runs).
    Output:
        dict with the shape of AskResponse (FastAPI checks it and turns it into JSON).
        Raises HTTPException 429 if today's question cap is used up.
    Example:
        POST /ask {"question": "¿El aguinaldo paga ISR?"}
        -> {"sentences": [...], "abstained": false, "sources": [...], "latency_seconds": 7.4}
    """
    # Checked before spending anything: a 429 costs nothing. (Invalid requests
    # never get here: FastAPI answers 422 first, so they don't use a slot.)
    if not take_daily_slot():
        raise HTTPException(
            status_code=429,
            detail="Se alcanzó el límite diario de preguntas de esta demo. Intenta mañana.",
        )

    answered = answer_question(
        request.question,
        resources["client"],
        resources["matrix"],
        resources["chunks"],
        resources["index_info"],
    )
    return {
        "sentences": answered["sentences"],
        "abstained": answered["abstained"],
        "sources": cited_sources(answered["citations"], answered["top_chunks"]),
        "latency_seconds": round(answered["latency_seconds"], 2),
    }
