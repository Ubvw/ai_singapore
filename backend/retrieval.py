"""FAISS retrieval over pre-built pathology patch index."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import faiss
import numpy as np

INDEX_NAME = "pathology_db.faiss"
META_NAME = "metadata.json"
PATCHES_SUBDIR = "patches"


def default_db_dir() -> Path:
    env = os.environ.get("PATHLENS_DB_DIR")
    if env:
        return Path(env).resolve()
    return (Path(__file__).resolve().parent / "db").resolve()


class PathologyRetrieval:
    """Loads FAISS index + metadata; serves similarity search and patch URLs."""

    def __init__(self, db_dir: Path | None = None) -> None:
        self.db_dir = Path(db_dir) if db_dir is not None else default_db_dir()
        self.index_path = self.db_dir / INDEX_NAME
        self.meta_path = self.db_dir / META_NAME
        self.patches_dir = self.db_dir / PATCHES_SUBDIR
        self._index: faiss.Index | None = None
        self._metadata: list[dict[str, Any]] = []
        self._loaded = False
        self._empty_reason: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.index_path.is_file():
            self._empty_reason = f"Missing index file: {self.index_path}"
            return
        if not self.meta_path.is_file():
            self._empty_reason = f"Missing metadata: {self.meta_path}"
            return
        self._index = faiss.read_index(str(self.index_path))
        with open(self.meta_path, encoding="utf-8") as f:
            self._metadata = json.load(f)
        if self._index.ntotal != len(self._metadata):
            self._empty_reason = (
                f"Index size {self._index.ntotal} != metadata length {len(self._metadata)}"
            )
            self._index = None
            self._metadata = []
            return
        self._loaded = True

    @property
    def is_ready(self) -> bool:
        return self._loaded and self._index is not None

    @property
    def empty_reason(self) -> str | None:
        return self._empty_reason

    def find_similar(
        self,
        embedding: np.ndarray | list[float],
        top_k: int = 5,
        patch_url_prefix: str = "/db/patches",
    ) -> tuple[list[dict[str, Any]], bool]:
        """
        Returns (cases, low_confidence_match).
        low_confidence_match is True when the top-1 similarity is below 50%.
        """
        if not self.is_ready or self._index is None:
            return [], True

        q = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        k = min(top_k, int(self._index.ntotal))
        scores, indices = self._index.search(q, k)

        cases: list[dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0].tolist(), indices[0].tolist()), start=1):
            if idx < 0 or idx >= len(self._metadata):
                continue
            meta = self._metadata[idx]
            sim_pct = max(0.0, min(100.0, float(score) * 100.0))
            patch_id = meta.get("patch_id", f"{idx:06d}")
            cases.append(
                {
                    "rank": rank,
                    "similarity": round(sim_pct, 1),
                    "label": meta.get("label", ""),
                    "cancer_type": meta.get("cancer_type", ""),
                    "source": meta.get("source", ""),
                    "patch_id": patch_id,
                    "patch_url": f"{patch_url_prefix}/{patch_id}.jpg",
                }
            )

        low_conf = True
        if cases:
            low_conf = cases[0]["similarity"] < 50.0
        elif self.is_ready:
            low_conf = True

        return cases, low_conf


_retrieval_singleton: PathologyRetrieval | None = None


def get_retrieval(db_dir: Path | None = None) -> PathologyRetrieval:
    """Shared retriever for the app (optional db_dir for tests)."""
    global _retrieval_singleton
    if db_dir is not None:
        return PathologyRetrieval(db_dir)
    if _retrieval_singleton is None:
        _retrieval_singleton = PathologyRetrieval()
    return _retrieval_singleton


def reset_retrieval_singleton() -> None:
    global _retrieval_singleton
    _retrieval_singleton = None
