"""Dense retrieval: sentence embeddings + cosine similarity, fully in memory.

With 78 (core) or 195 (full) indicators there is no need for a vector database: the document matrix is
a small numpy array. Document embeddings are cached on disk, keyed by model, revision and the exact
text list, so runs are fast and reproducible; the model name and revision are recorded on the retriever
and must be reported with any result. No fine-tuning is done.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

from esg_gpt import config
from esg_gpt.retrieval.documents import IndicatorDoc
from esg_gpt.retrieval.lexical import Hit, _top

_MODELS: dict[str, object] = {}


def _load(model_name: str):
    if model_name not in _MODELS:
        from sentence_transformers import SentenceTransformer  # heavy import, only when needed
        _MODELS[model_name] = SentenceTransformer(model_name, device="cpu")
    return _MODELS[model_name]


def model_revision(model, model_name: str = "") -> str:
    """Exact model snapshot (git commit hash on the Hugging Face hub) for reproducibility reporting."""
    try:
        h = model[0].auto_model.config._commit_hash
        if h:
            return str(h)
    except Exception:  # pragma: no cover - defensive
        pass
    try:  # fall back to the local hub cache: refs/main holds the snapshot hash that was downloaded
        from huggingface_hub.constants import HF_HUB_CACHE
        from pathlib import Path
        ref = Path(HF_HUB_CACHE) / ("models--" + model_name.replace("/", "--")) / "refs" / "main"
        if ref.exists():
            return ref.read_text().strip()
    except Exception:  # pragma: no cover - defensive
        pass
    return "unknown"


class EmbeddingRetriever:
    def __init__(self, docs: list[IndicatorDoc], model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 include_meta: bool = True, query_prefix: str = "", doc_prefix: str = "",
                 cache: bool = True) -> None:
        self.docs, self.model_name = docs, model_name
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        self._model = _load(model_name)
        self.model_revision = model_revision(self._model, model_name)
        short = model_name.split("/")[-1]
        self.name = (f"emb({short},meta={include_meta},qprefix={'yes' if query_prefix else 'no'})")
        texts = [doc_prefix + d.text(include_meta) for d in docs]
        self._m = self._doc_matrix(texts, cache)
        self._qcache: dict[str, np.ndarray] = {}

    def _doc_matrix(self, texts: list[str], cache: bool) -> np.ndarray:
        key = hashlib.sha1(("\n".join(texts) + self.model_name + self.model_revision).encode()).hexdigest()[:12]
        path = config.PROCESSED / "embeddings" / f"{re.sub(r'[^a-zA-Z0-9]+', '_', self.model_name)}_{key}.npy"
        if cache and path.exists():
            return np.load(path)
        m = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        if cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, m)
        return m

    def _q(self, query: str) -> np.ndarray:
        if query not in self._qcache:
            self._qcache[query] = self._model.encode([self.query_prefix + query], normalize_embeddings=True,
                                                     show_progress_bar=False, convert_to_numpy=True)[0]
        return self._qcache[query]

    def scores(self, query: str) -> np.ndarray:
        return self._m @ self._q(query)          # cosine similarity (vectors are normalised)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return _top(self.docs, self.scores(query), k)
