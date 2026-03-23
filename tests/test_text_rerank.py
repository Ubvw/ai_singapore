from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from text_rerank import EMPTY_NOTE, rerank_and_filter_cases


def test_rerank_filters_below_text_min(tmp_path: Path) -> None:
    patches = tmp_path / "patches"
    patches.mkdir()
    for pid in ("000001", "000002"):
        Image.new("RGB", (8, 8), (1, 2, 3)).save(patches / f"{pid}.jpg")

    text_emb = np.array([1.0, 0.0], dtype=np.float32)

    def embed_img(img: Image.Image) -> np.ndarray:
        # Orthogonal to text_emb → cosine 0 → text_sim 0%
        return np.array([0.0, 1.0], dtype=np.float32)

    cases: list[dict[str, Any]] = [
        {"rank": 1, "similarity": 95.0, "patch_id": "000001", "label": "A", "cancer_type": "X", "source": "S"},
        {"rank": 2, "similarity": 90.0, "patch_id": "000002", "label": "B", "cancer_type": "Y", "source": "S"},
    ]

    out, low, note = rerank_and_filter_cases(
        cases,
        text_emb,
        patches,
        embed_img,
        w_img=0.5,
        w_text=0.5,
        text_sim_min=20.0,
        top_k=5,
    )
    assert out == []
    assert low is True
    assert note == EMPTY_NOTE


def test_rerank_keeps_and_sorts_by_combined(tmp_path: Path) -> None:
    patches = tmp_path / "patches"
    patches.mkdir()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(patches / "000001.jpg")
    Image.new("RGB", (8, 8), (1, 2, 3)).save(patches / "000002.jpg")

    text_emb = np.array([1.0, 0.0], dtype=np.float32)

    def embed_img(img: Image.Image) -> np.ndarray:
        p = np.array(img.getpixel((0, 0)), dtype=np.float32)
        if p[0] > 5:
            return np.array([1.0, 0.0], dtype=np.float32)
        v = np.array([0.6, 0.8], dtype=np.float32)
        return v / np.linalg.norm(v)

    cases: list[dict[str, Any]] = [
        {"rank": 1, "similarity": 70.0, "patch_id": "000002", "label": "B", "cancer_type": "Y", "source": "S"},
        {"rank": 2, "similarity": 80.0, "patch_id": "000001", "label": "A", "cancer_type": "X", "source": "S"},
    ]

    out, low, note = rerank_and_filter_cases(
        cases,
        text_emb,
        patches,
        embed_img,
        w_img=0.5,
        w_text=0.5,
        text_sim_min=50.0,
        top_k=5,
    )
    assert note is None
    assert len(out) == 2
    assert out[0]["patch_id"] == "000001"
    assert out[0]["rank"] == 1
    assert "image_similarity" in out[0]
    assert "text_similarity" in out[0]
    assert out[0]["similarity"] == 90.0
    assert low is False


def test_rerank_empty_cases() -> None:
    out, low, note = rerank_and_filter_cases(
        [],
        np.ones(4, dtype=np.float32),
        Path("/nonexistent"),
        lambda _i: np.ones(4, dtype=np.float32),
        w_img=0.5,
        w_text=0.5,
        text_sim_min=0.0,
        top_k=5,
    )
    assert out == []
    assert low is True
    assert note is None
