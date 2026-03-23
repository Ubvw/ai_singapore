"""Rerank FAISS neighbors using PLIP text vs patch-image cross-modal similarity."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

EMPTY_NOTE = (
    "No database patches met the minimum text agreement threshold for your clinical context. "
    "Try broader wording, or run without text to use image-only similarity."
)


def rerank_and_filter_cases(
    cases: list[dict[str, Any]],
    text_emb: np.ndarray,
    patches_dir: Path,
    embed_image_fn: Callable[[Image.Image], np.ndarray],
    *,
    w_img: float,
    w_text: float,
    text_sim_min: float,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """
    For each case, load patch JPEG, embed image, compute text↔patch cosine as text_similarity %.
    Keep cases with text_similarity >= text_sim_min, sort by combined score, return top_k.

    Returns (filtered_cases, low_confidence_match, retrieval_note_or_none).
    """
    if not cases:
        return [], True, None

    te = np.asarray(text_emb, dtype=np.float32).reshape(-1)
    te = te / (np.linalg.norm(te) + 1e-12)

    scored: list[tuple[float, dict[str, Any]]] = []

    for c in cases:
        patch_id = c.get("patch_id", "")
        path = patches_dir / f"{patch_id}.jpg"
        if not path.is_file():
            continue
        try:
            img = Image.open(path).convert("RGB")
            pe = np.asarray(embed_image_fn(img), dtype=np.float32).reshape(-1)
        except OSError:
            continue

        pe = pe / (np.linalg.norm(pe) + 1e-12)
        cos = float(np.clip(np.dot(te, pe), -1.0, 1.0))
        text_sim_pct = round(cos * 100.0, 1)

        if text_sim_pct < text_sim_min:
            continue

        img_pct = float(c.get("similarity", 0.0))
        img_01 = max(0.0, min(1.0, img_pct / 100.0))
        text_01 = max(0.0, min(1.0, text_sim_pct / 100.0))
        combined_01 = w_img * img_01 + w_text * text_01
        combined_pct = round(combined_01 * 100.0, 1)

        row = {
            **c,
            "image_similarity": round(img_pct, 1),
            "text_similarity": text_sim_pct,
            "similarity": combined_pct,
        }
        scored.append((combined_01, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    out = [r for _, r in scored[:top_k]]

    for i, row in enumerate(out, start=1):
        row["rank"] = i

    if not out:
        return [], True, EMPTY_NOTE

    low_conf = out[0]["similarity"] < 50.0
    return out, low_conf, None
