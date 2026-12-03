# The public demo: the Streamlit page in saved-answers-only mode (no API key, no model calls, no cost).
# Build from the project folder on a machine that has the store and the saved answers, which are not in git:
#   data/cartblanche.sqlite, data/images.json, cache/llm, cache/embeddings
# Deploy with: fly deploy   (see fly.toml and docs/DEPLOY.md)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.hf CARTBLANCHE_SAVED_ONLY=1
WORKDIR /app

# CPU-only torch keeps the image about 2 GB smaller; the embedding model is fetched once at build time
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY cartblanche ./cartblanche
RUN pip install ".[demo]" \
 && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY configs ./configs
COPY tasks ./tasks
COPY demo ./demo
COPY .streamlit ./.streamlit
COPY data/cartblanche.sqlite data/images.json ./data/
COPY cache ./cache

EXPOSE 8080
CMD ["streamlit", "run", "demo/app.py", "--server.port", "8080", "--server.address", "0.0.0.0", \
     "--server.headless", "true", "--browser.gatherUsageStats", "false"]
