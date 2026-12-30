# Dockerfile — Phase 6: the API + UI in one image.
#
# Build (from the project root; data/processed/index/ must exist, run build_index.py first):
#     docker build -t rag-sat .
# Run (the API key enters HERE, at run time, never inside the image):
#     docker run --rm --env-file .env -p 8000:8000 rag-sat
# Then open http://127.0.0.1:8000/
#
# .env must be written WITHOUT quotes: OPENAI_API_KEY=sk-...
# python-dotenv removes quotes, but "docker --env-file" keeps them as part of
# the value, and OpenAI then rejects the key (401).
#
# Every instruction creates a "layer". Docker reuses (caches) a layer if
# nothing it depends on changed, so the slow step (installing dependencies)
# goes BEFORE copying the code, which changes often.

# Base: Debian with Python 3.12 already installed ("slim" = without extra tools).
FROM python:3.12-slim

# uv, copied from its official image, pinned to the same version used locally.
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

# Use the Python 3.12 of the base image; never download another one.
ENV UV_PYTHON_DOWNLOADS=never

# Every path below is relative to /app, the same as the project root locally
# (the code reads "data/processed/index/..." relative to it).
WORKDIR /app

# 1) Dependencies only. These files rarely change, so this layer is cached
#    and a code change does not reinstall everything.
#    --frozen: install exactly what uv.lock says, fail if it is out of date.
#    --no-install-project: only the dependencies, the code is not copied yet.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project

# 2) The code that runs when answering a question.
COPY retrieval/ retrieval/
COPY generation/ generation/
COPY api/ api/

# 3) The prebuilt index: the SAME one the eval measured (no OpenAI call at build).
#    Only the adopted one (search.ADOPTED_EMBEDDING = "large"); the small
#    baseline index stays in git for the eval, not in the image.
COPY data/processed/index_large/ data/processed/index_large/

# Put the .venv created by uv first in PATH, so "uvicorn" is its uvicorn.
ENV PATH="/app/.venv/bin:$PATH"

# Documents the default port (the real mapping is "docker run -p"; Render uses $PORT).
EXPOSE 8000

# --host 0.0.0.0: listen on every network interface of the container. With the
# default 127.0.0.1, only programs INSIDE the container could reach it.
# --port ${PORT:-8000}: deploy platforms (Render) say which port to listen on
# with the PORT variable; locally it does not exist, so 8000 is used.
# "sh -c": the JSON form of CMD does not expand variables by itself, a shell does.
# "exec": the shell is replaced by uvicorn, so uvicorn receives the platform's
# stop signal (SIGTERM) directly and shuts down cleanly.
CMD ["sh", "-c", "exec uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
