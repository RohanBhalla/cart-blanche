# The public demo: the Streamlit page in saved-answers-only mode (no API key, no model calls, no cost).
# Build it on a machine that has the store and the saved answers, which are not in git, after
#   python -m cartblanche.eval.public_demo
# (it saves the vectors the replays need, so the image needs no PyTorch). Steps in docs/DEPLOY.md.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 CARTBLANCHE_SAVED_ONLY=1
WORKDIR /app

# The project's dependencies without sentence-transformers (and so without PyTorch, about 500 MB of memory):
# in saved-answers-only mode every vector comes from cache/embeddings.
RUN pip install "pydantic>=2.7" "pyyaml>=6.0" "litellm>=1.109.1" "python-dotenv>=1.0" numpy "streamlit>=1.40"
COPY pyproject.toml ./
COPY cartblanche ./cartblanche
RUN pip install --no-deps .

COPY configs ./configs
COPY tasks ./tasks
COPY demo ./demo
COPY .streamlit ./.streamlit
COPY data/cartblanche.sqlite data/images.json ./data/
COPY cache ./cache

# Render (and most hosts) say which port to listen on in $PORT
EXPOSE 10000
CMD streamlit run demo/app.py --server.port ${PORT:-10000} --server.address 0.0.0.0 \
    --server.headless true --browser.gatherUsageStats false
