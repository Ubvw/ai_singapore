from __future__ import annotations

import io
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tests.utils_db import write_mini_db


@pytest.fixture
def client(mini_db_and_query, monkeypatch):
    monkeypatch.setenv("PATHLENS_SKIP_LLM", "1")
    db_dir, query_vec = mini_db_and_query

    import main as main_module
    from retrieval import PathologyRetrieval

    r = PathologyRetrieval(db_dir)

    def fake_embed(_img: Image.Image) -> np.ndarray:
        return query_vec.astype("float32")

    def fake_analyze(
        _img: Image.Image,
        _cases: list[dict[str, Any]],
        clinical_context: str | None = None,
    ) -> str:
        return "**Tissue Classification**: Test tissue.\n**Key Findings**: None.\n**Recommended Next Steps**: None.\nNote: stub."

    qn = (query_vec / np.linalg.norm(query_vec)).astype(np.float32)

    def fake_embed_text(_s: str) -> np.ndarray:
        # Same direction as patch/query embeddings so text↔patch agreement passes threshold.
        return qn.copy()

    main_module.app.dependency_overrides[main_module.get_retriever] = lambda: r
    main_module.app.dependency_overrides[main_module.get_embed_fn] = lambda: fake_embed
    main_module.app.dependency_overrides[main_module.get_embed_text_fn] = lambda: fake_embed_text
    main_module.app.dependency_overrides[main_module.get_analyze_fn] = lambda: fake_analyze

    with TestClient(main_module.app) as c:
        yield c

    main_module.app.dependency_overrides.clear()


def test_health(client) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["index_ready"] is True


def test_analyze_with_clinical_context(client) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(100, 50, 25)).save(buf, format="PNG")
    buf.seek(0)
    r = client.post(
        "/analyze",
        files={"file": ("x.png", buf, "image/png")},
        data={"clinical_context": "colorectal biopsy"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["text_rerank_applied"] is True
    assert data["retrieval_note"] is None
    assert len(data["similar_cases"]) >= 1
    assert "image_similarity" in data["similar_cases"][0]


def test_analyze_png(client) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(200, 100, 50)).save(buf, format="PNG")
    buf.seek(0)
    r = client.post("/analyze", files={"file": ("x.png", buf, "image/png")})
    assert r.status_code == 200
    data = r.json()
    assert data["index_ready"] is True
    assert len(data["similar_cases"]) == 5
    assert "stub" in data["analysis"].lower() or "skipped" in data["analysis"].lower()


def test_analyze_rejects_large(monkeypatch, tmp_path) -> None:
    write_mini_db(tmp_path, dim=8)
    import main as main_module
    from retrieval import PathologyRetrieval

    r = PathologyRetrieval(tmp_path)
    main_module.app.dependency_overrides[main_module.get_retriever] = lambda: r
    main_module.app.dependency_overrides[main_module.get_embed_fn] = lambda: lambda _i: np.ones(8, dtype=np.float32)
    main_module.app.dependency_overrides[main_module.get_analyze_fn] = lambda: lambda *_a, **_k: "ok"

    big = b"x" * (11 * 1024 * 1024)
    with TestClient(main_module.app) as c:
        r = c.post("/analyze", files={"file": ("huge.jpg", big, "image/jpeg")})
        assert r.status_code == 400
    main_module.app.dependency_overrides.clear()
