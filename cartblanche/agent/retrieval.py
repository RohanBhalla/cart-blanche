"""Rank texts by how close their meaning is to a query (used to pick relevant history).

Each history item's vector is computed once and saved on disk (cache/embeddings/), keyed by
the model name and the item's text, so later tasks and configs reuse it. Only the request is
embedded fresh. Callers pass only the shopper's visible history (their own purchases before
the task's as_of), so the ranking never sees other users or the held-out purchase.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
CACHE_DIR = Path("cache/embeddings")


# Saved-vectors-only mode (the public demo, which has no PyTorch): a text with no saved vector raises
# NoSavedAnswer instead of loading the model.
SAVED_ONLY = False


@lru_cache(maxsize=1)
def _model():
    if SAVED_ONLY:
        from cartblanche.llm import NoSavedAnswer
        raise NoSavedAnswer("no saved embedding for this text")
    from sentence_transformers import SentenceTransformer  # imported here: it loads PyTorch (about 500 MB)

    # CPU on purpose: the Mac GPU backend crashes on some machines, and this model is small.
    return SentenceTransformer(MODEL_NAME, device="cpu")


def _cache_file(text: str, cache_dir: Path, kind: str = "") -> Path:
    key = hashlib.sha256(f"{MODEL_NAME}\n{kind}{text}".encode()).hexdigest()
    return cache_dir / f"{key}.npy"


def _save(path: Path, vector: np.ndarray) -> None:
    """Write then rename, so a run working in parallel never reads a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.save(f, vector)
    os.replace(tmp, path)


def embed_items(texts: list[str], cache_dir: Path | None = None) -> np.ndarray:
    """One vector per text, read from the disk cache when present; only new texts are encoded."""
    cache_dir = cache_dir or CACHE_DIR
    vectors: list[np.ndarray | None] = [None] * len(texts)
    missing = []
    for i, text in enumerate(texts):
        path = _cache_file(text, cache_dir)
        if path.exists():
            vectors[i] = np.load(path)
        else:
            missing.append(i)
    if missing:
        new = _model().encode([texts[i] for i in missing])
        for i, vector in zip(missing, new):
            vectors[i] = vector
            _save(_cache_file(texts[i], cache_dir), vector)
    return np.stack(vectors)


def embed_query(text: str, cache_dir: Path | None = None) -> np.ndarray:
    """A request's or a search's vector, saved on disk like the items (under its own key: a single text is encoded
    on its own, not in a batch)."""
    path = _cache_file(text, cache_dir or CACHE_DIR, kind="query\n")
    if path.exists():
        return np.load(path)
    vector = _model().encode(text)
    _save(path, vector)
    return vector


def rank_by_similarity(query: str, texts: list[str], k: int = 10, cache_dir: Path | None = None) -> list[int]:
    """Positions of the k texts closest in meaning to the query, best first.

    The ranking itself is saved too, so the public demo (no PyTorch) can replay it. It is sorted with PyTorch, as
    it always was: a shopper who bought the same item twice has exactly tied scores, and PyTorch orders ties in its
    own way, which a NumPy sort does not reproduce (the history shown, and so the prompt, would change)."""
    if not texts:
        return []
    cache_dir = cache_dir or CACHE_DIR
    path = _cache_file("\x00".join([query, *texts, str(k)]), cache_dir, kind="rank\n")
    if path.exists():
        return [int(i) for i in np.load(path)]
    if SAVED_ONLY:
        from cartblanche.llm import NoSavedAnswer
        raise NoSavedAnswer("no saved ranking for this history")
    import torch  # only here, for its sort (see above)

    q, items = embed_query(query, cache_dir), embed_items(texts, cache_dir)
    qn = q / max(float(np.linalg.norm(q)), 1e-12)
    itn = items / np.maximum(np.linalg.norm(items, axis=1, keepdims=True), 1e-12)
    order = [int(i) for i in torch.tensor((itn @ qn).astype(np.float32)).argsort(descending=True)[:k]]
    _save(path, np.array(order, dtype=np.int64))
    return order
