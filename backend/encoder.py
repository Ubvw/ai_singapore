"""PLIP image encoder (swap MODEL_ID for CONCH when access is available)."""

from __future__ import annotations

import os
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = os.environ.get("PATHLENS_ENCODER_MODEL", "vinid/plip")

_model: CLIPModel | None = None
_processor: CLIPProcessor | None = None


def _hf_token() -> str | None:
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return t if t else None


def _load_encoder() -> tuple[CLIPModel, CLIPProcessor]:
    global _model, _processor
    if _model is None or _processor is None:
        token = _hf_token()
        kwargs = {"token": token} if token else {}
        _processor = CLIPProcessor.from_pretrained(MODEL_ID, **kwargs)
        _model = CLIPModel.from_pretrained(MODEL_ID, **kwargs)
        _model.eval()
    return _model, _processor


def get_embedding_dim() -> int:
    model, _ = _load_encoder()
    return int(model.config.projection_dim)


def _features_tensor(out: torch.Tensor | object) -> torch.Tensor:
    if hasattr(out, "pooler_output"):
        return out.pooler_output  # type: ignore[no-any-return]
    return out  # type: ignore[return-value]


def embed_image(image: Image.Image) -> np.ndarray:
    """Return L2-normalized float32 embedding (1D)."""
    model, processor = _load_encoder()
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        out = model.get_image_features(**inputs)
    features = _features_tensor(out)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().cpu().numpy().astype("float32")


def embed_text(text: str, max_length: int = 256) -> np.ndarray:
    """Return L2-normalized float32 text embedding (same space as embed_image)."""
    t = (text or "").strip()
    if not t:
        raise ValueError("embed_text requires non-empty text")
    model, processor = _load_encoder()
    inputs = processor(
        text=[t],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    with torch.no_grad():
        out = model.get_text_features(**inputs)
    features = _features_tensor(out)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().cpu().numpy().astype("float32")


def reset_encoder_cache() -> None:
    """Test helper: unload model from memory."""
    global _model, _processor
    _model = None
    _processor = None
