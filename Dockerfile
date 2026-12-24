FROM python:3.12-slim

WORKDIR /app

# Some wheels in the dependency chain (e.g. chromadb's) need a compiler if
# no prebuilt wheel matches this exact base image.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY agent agent
COPY classification classification
COPY ingestion ingestion
COPY retrieval retrieval
COPY shared shared
COPY ticketing ticketing
COPY KnowledgeBase KnowledgeBase
COPY chainlit.md ./
COPY .chainlit .chainlit

RUN pip install --no-cache-dir -e ".[ui]"

# The Chroma index is built in CI before `docker build` runs (see
# buildspec.yml's pre_build phase), not here -- indexing needs
# OPENAI_API_KEY at build time, and this image's own build should not
# require a secret to produce a valid, reusable layer history.
COPY chroma_db chroma_db

EXPOSE 8000

CMD ["chainlit", "run", "agent/chainlit_app.py", "--host", "0.0.0.0", "--port", "8000", "--headless"]
