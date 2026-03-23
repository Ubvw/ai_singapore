"""PathLens AI FastAPI app: /analyze, static DB patches, SPA frontend."""

from __future__ import annotations

import io
import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from analysis import run_analysis
from encoder import embed_image, embed_text
from retrieval import PathologyRetrieval, get_retrieval
from text_rerank import rerank_and_filter_cases

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

BACKEND_ROOT = Path(__file__).resolve().parent
DB_DIR = BACKEND_ROOT / "db"
FRONTEND_DIR = REPO_ROOT / "frontend"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/jpg"}

app = FastAPI(title="PathLens AI", version="0.1.0", docs_url="/api-docs", openapi_url="/api/openapi.json")


def get_retriever() -> PathologyRetrieval:
    return get_retrieval()


def get_embed_fn() -> Callable[[Image.Image], Any]:
    return embed_image


def get_embed_text_fn() -> Callable[[str], np.ndarray]:
    return embed_text


def get_analyze_fn() -> Callable[..., str]:
    return run_analysis


@app.get("/health")
def health(retriever: Annotated[PathologyRetrieval, Depends(get_retriever)]) -> dict[str, Any]:
    return {
        "status": "ok",
        "index_ready": retriever.is_ready,
        "detail": retriever.empty_reason,
    }


@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    clinical_context: str | None = Form(None),
    retriever: PathologyRetrieval = Depends(get_retriever),
    embed_fn: Callable[[Image.Image], Any] = Depends(get_embed_fn),
    embed_text_fn: Callable[[str], np.ndarray] = Depends(get_embed_text_fn),
    analyze_fn: Callable[..., str] = Depends(get_analyze_fn),
) -> JSONResponse:
    if file.content_type not in ALLOWED_TYPES and not (
        file.filename and file.filename.lower().endswith((".jpg", ".jpeg", ".png"))
    ):
        raise HTTPException(status_code=400, detail="Only JPG and PNG images are supported.")

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except OSError:
        raise HTTPException(status_code=400, detail="Could not read image file.") from None

    context = (clinical_context or "").strip()

    if not retriever.is_ready:
        return JSONResponse(
            {
                "similar_cases": [],
                "analysis": (
                    "Similar-case search is unavailable because the vector index has not been built yet. "
                    f"{retriever.empty_reason or ''}".strip()
                ),
                "low_confidence_match": True,
                "index_ready": False,
                "text_rerank_applied": False,
                "retrieval_note": None,
            }
        )

    embedding = embed_fn(image)
    pool = int(os.environ.get("PATHLENS_RERANK_POOL", "15")) if context else 5
    similar, low_conf = retriever.find_similar(embedding, top_k=pool)

    retrieval_note: str | None = None
    text_rerank_applied = False

    if context:
        text_rerank_applied = True
        w_img = float(os.environ.get("PATHLENS_RERANK_W_IMG", "0.55"))
        w_text = float(os.environ.get("PATHLENS_RERANK_W_TEXT", "0.45"))
        text_min = float(os.environ.get("PATHLENS_TEXT_SIM_MIN", "20"))
        text_emb = embed_text_fn(context)
        similar, low_conf, retrieval_note = rerank_and_filter_cases(
            similar,
            text_emb,
            retriever.patches_dir,
            embed_fn,
            w_img=w_img,
            w_text=w_text,
            text_sim_min=text_min,
            top_k=5,
        )
    else:
        similar = similar[:5]

    skip_llm = os.environ.get("PATHLENS_SKIP_LLM", "").lower() in ("1", "true", "yes")
    if skip_llm:
        analysis_text = (
            "LLM analysis skipped (PATHLENS_SKIP_LLM). "
            "Remove this env var to run MedGemma (requires HF_TOKEN)."
        )
    else:
        try:
            analysis_text = analyze_fn(image, similar, clinical_context=context or None)
        except RuntimeError as e:
            analysis_text = (
                f"Could not run MedGemma analysis: {e}. "
                "Set HF_TOKEN and accept model terms on Hugging Face, or set PATHLENS_SKIP_LLM=1 for retrieval-only."
            )

    return JSONResponse(
        {
            "similar_cases": similar,
            "analysis": analysis_text,
            "low_confidence_match": low_conf,
            "index_ready": True,
            "text_rerank_applied": text_rerank_applied,
            "retrieval_note": retrieval_note,
        }
    )


app.mount("/db", StaticFiles(directory=str(DB_DIR)), name="db")
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
