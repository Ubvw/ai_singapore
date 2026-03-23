from __future__ import annotations

import numpy as np

from retrieval import PathologyRetrieval

from tests.utils_db import write_mini_db


def test_find_similar_order_and_shape(tmp_path, mini_db_and_query) -> None:
    db_dir, query = mini_db_and_query
    r = PathologyRetrieval(db_dir)
    assert r.is_ready
    cases, low = r.find_similar(query, top_k=5)
    assert len(cases) == 5
    assert cases[0]["rank"] == 1
    assert cases[0]["similarity"] > 99.0
    assert cases[0]["patch_id"] == "000001"
    assert cases[0]["patch_url"] == "/db/patches/000001.jpg"
    assert not low


def test_low_confidence_when_weak_match(tmp_path) -> None:
    # All index vectors live in subspace of dims 1..7; query along dim 0 only → ~orthogonal.
    import json

    import faiss
    from PIL import Image

    db = tmp_path
    patches = db / "patches"
    patches.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    dim = 8
    vecs = []
    meta = []
    for i in range(8):
        v = np.zeros(dim, dtype=np.float32)
        v[1:] = rng.standard_normal(dim - 1).astype(np.float32)
        v = v / np.linalg.norm(v)
        vecs.append(v)
        pid = f"{i + 1:06d}"
        meta.append({"patch_id": pid, "label": f"L{i}", "cancer_type": "T", "source": "U"})
        Image.new("RGB", (32, 32), (10, 10, 10)).save(patches / f"{pid}.jpg")
    index = faiss.IndexFlatIP(dim)
    index.add(np.stack(vecs))
    faiss.write_index(index, str(db / "pathology_db.faiss"))
    (db / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    r = PathologyRetrieval(db)
    q = np.zeros(dim, dtype=np.float32)
    q[0] = 1.0
    cases, low = r.find_similar(q, top_k=5)
    assert len(cases) == 5
    assert cases[0]["similarity"] < 50.0
    assert low


def test_missing_index_graceful(tmp_path) -> None:
    r = PathologyRetrieval(tmp_path)
    assert not r.is_ready
    cases, low = r.find_similar(np.ones(8, dtype=np.float32), top_k=5)
    assert cases == []
    assert low
