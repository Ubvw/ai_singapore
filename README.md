# PathLens AI

Assistive cancer pathology prototype: **similar-case retrieval** (PLIP + FAISS) plus **MedGemma 4B** analysis. See [README (1).md](README%20(1).md) for the full product brief.

> Research prototype only — not for clinical use.

## Prerequisites

- Python 3.10+ (tested on 3.12)
- [uv](https://docs.astral.sh/uv/) package manager
- Hugging Face account: accept terms for [`google/medgemma-4b-it`](https://huggingface.co/google/medgemma-4b-it) and set `HF_TOKEN`

## Quick start (Windows / PowerShell)

```powershell
cd c:\Users\ubvw\Desktop\ai_singapore

uv venv
.\.venv\Scripts\activate

uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
uv pip install -r requirements-dev.txt

copy .env.example .env
# Edit .env: HF_TOKEN=hf_...

uv run huggingface-cli login
```

### Build the vector database (one-time, ~10–20+ minutes on CPU)

```powershell
uv run python scripts/build_db.py
```

Outputs under `backend/db/`: `pathology_db.faiss`, `metadata.json`, and `patches/*.jpg`.

### Run the app

```powershell
Set-Location backend
uv run uvicorn main:app --reload --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). API docs: [http://127.0.0.1:8000/api-docs](http://127.0.0.1:8000/api-docs).

### Retrieval-only mode (no MedGemma)

If you need to demo without an LLM:

```powershell
$env:PATHLENS_SKIP_LLM="1"
```

### Tests

```powershell
uv run pytest
```

### Pre-cache demo responses

With the server running and the DB built:

```powershell
uv run python scripts/precache_demo.py --input demo_images/ --output demo_cache/ --base-url http://127.0.0.1:8000
```

In-process (loads PLIP + MedGemma; slow):

```powershell
uv run python scripts/precache_demo.py --input demo_images/ --output demo_cache/ --local
```

Place demo patches in `demo_images/` (see folder placeholder).

## Layout

- `backend/` — FastAPI app, encoder, retrieval, analysis, `db/`
- `frontend/` — static SPA (HTML / CSS / JS)
- `scripts/` — `build_db.py`, `precache_demo.py`
- `tests/` — pytest (mocked API + FAISS unit tests)

## Environment variables

| Variable | Purpose |
|----------|---------|
| `HF_TOKEN` | Hugging Face token for MedGemma (and optional gated models) |
| `PATHLENS_DB_DIR` | Override path to folder containing `pathology_db.faiss` and `metadata.json` |
| `PATHLENS_SKIP_LLM` | If `1` / `true`, skip MedGemma and return retrieval only |
| `PATHLENS_ENCODER_MODEL` | Default `vinid/plip`; set to `MahmoodLab/conch` when approved |
| `PATHLENS_MAX_NEW_TOKENS` | MedGemma generation cap (default `512`) |
| `PATHLENS_RERANK_POOL` | When `clinical_context` is sent, FAISS retrieves this many neighbors before text filter/rerank (default `15`) |
| `PATHLENS_RERANK_W_IMG` | Weight for image similarity in combined score (default `0.55`) |
| `PATHLENS_RERANK_W_TEXT` | Weight for text↔patch cross-modal similarity (default `0.45`) |
| `PATHLENS_TEXT_SIM_MIN` | Hard minimum text↔patch similarity % to keep a candidate (default `20`) |

Optional **clinical context** in the UI (or form field `clinical_context` on `POST /analyze`) enables PLIP text embeddings, cross-modal agreement with each candidate patch, combined reranking, and exclusion of patches below `PATHLENS_TEXT_SIM_MIN`.

## License

MIT (align with your hackathon submission as needed).
