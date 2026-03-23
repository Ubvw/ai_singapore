from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from PIL import Image


def write_mini_db(db: Path, dim: int = 8) -> np.ndarray:
    """Create pathology_db.faiss, metadata.json, and patch JPEGs. Returns query vector (row 0)."""
    db.mkdir(parents=True, exist_ok=True)
    patches = db / "patches"
    patches.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    vecs: list[np.ndarray] = []
    meta: list[dict] = []
    for i in range(8):
        v = rng.standard_normal(dim).astype("float32")
        v = v / np.linalg.norm(v)
        vecs.append(v.copy())
        pid = f"{i + 1:06d}"
        meta.append(
            {
                "patch_id": pid,
                "label": f"Label-{i}",
                "cancer_type": "Test",
                "source": "UnitTest",
            }
        )
        Image.new("RGB", (48, 48), color=(min(255, i * 32), 80, 120)).save(
            patches / f"{pid}.jpg", format="JPEG"
        )
    mat = np.stack(vecs, axis=0).astype("float32")
    index = faiss.IndexFlatIP(dim)
    index.add(mat)
    faiss.write_index(index, str(db / "pathology_db.faiss"))
    (db / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return vecs[0].copy()
