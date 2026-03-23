"""MedGemma 4B multimodal analysis (CPU float32)."""

from __future__ import annotations

import os
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MEDGEMMA_ID = os.environ.get("PATHLENS_MEDGEMMA_MODEL", "google/medgemma-4b-it")

DISCLAIMER = (
    "This analysis is AI-generated and not a clinical diagnosis. "
    "Always consult a qualified pathologist."
)

_model: Any = None
_processor: Any = None


def _hf_token() -> str | None:
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return t if t else None


def _load_medgemma() -> tuple[Any, Any]:
    global _model, _processor
    if _model is None or _processor is None:
        token = _hf_token()
        if not token:
            raise RuntimeError(
                "HF_TOKEN is required for MedGemma. Set it in .env or the environment."
            )
        kwargs = {"token": token}
        _processor = AutoProcessor.from_pretrained(MEDGEMMA_ID, **kwargs)
        _model = AutoModelForImageTextToText.from_pretrained(
            MEDGEMMA_ID,
            dtype=torch.float32,
            device_map=None,
            **kwargs,
        )
        _model.eval()
        _model.to("cpu")
    return _model, _processor


def reset_analysis_cache() -> None:
    global _model, _processor
    _model = None
    _processor = None


def build_prompt(
    similar_cases: list[dict[str, Any]],
    clinical_context: str | None = None,
) -> str:
    lines = []
    for c in similar_cases:
        lines.append(
            f"{c['rank']}. {c['label']} ({c['cancer_type']}) — similarity: {c['similarity']}%"
        )
    case_lines = "\n".join(lines) if lines else "(No similar cases retrieved.)"
    ctx = ""
    cc = (clinical_context or "").strip()
    if cc:
        ctx = (
            "\nClinician-provided context (inform interpretation only; not verified ground truth):\n"
            f"{cc}\n"
        )
    return f"""You are an expert pathology AI assistant. Analyze the provided histopathology image.

The most visually similar cases from our confirmed pathology database are:
{case_lines}
{ctx}
Provide a structured analysis with exactly three sections using these headings:

**Tissue Classification**: Most likely tissue type and any notable subtypes.
**Key Findings**: Specific morphological observations of clinical relevance.
**Recommended Next Steps**: What a pathologist should consider next.

End with exactly: "Note: {DISCLAIMER}"
"""


def run_analysis(
    image: Image.Image,
    similar_cases: list[dict[str, Any]],
    clinical_context: str | None = None,
) -> str:
    model, processor = _load_medgemma()
    prompt = build_prompt(similar_cases, clinical_context=clinical_context)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    device = torch.device("cpu")
    tensor_inputs: dict[str, Any] = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            if v.is_floating_point():
                tensor_inputs[k] = v.to(device, dtype=torch.float32)
            else:
                tensor_inputs[k] = v.to(device)
        else:
            tensor_inputs[k] = v

    max_new = int(os.environ.get("PATHLENS_MAX_NEW_TOKENS", "512"))
    input_len = 0
    if "input_ids" in tensor_inputs and isinstance(tensor_inputs["input_ids"], torch.Tensor):
        input_len = int(tensor_inputs["input_ids"].shape[1])

    with torch.inference_mode():
        outputs = model.generate(**tensor_inputs, max_new_tokens=max_new, do_sample=False)

    seq = outputs[0]
    if input_len > 0 and seq.shape[0] > input_len:
        seq = seq[input_len:]
    text = processor.decode(seq, skip_special_tokens=True).strip()

    if DISCLAIMER.split(".")[0] not in text:
        text = f"{text}\n\nNote: {DISCLAIMER}"
    return text
