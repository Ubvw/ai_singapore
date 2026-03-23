<div align="center">

# 🔬 PathLens AI

### Assistive Cancer Pathology Intelligence Platform

![Status](https://img.shields.io/badge/status-hackathon%20prototype-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Inference](https://img.shields.io/badge/inference-CPU%20only-orange)
![Models](https://img.shields.io/badge/models-CONCH%20%2B%20MedGemma-purple)

> **Upload a histopathology image. Instantly retrieve visually similar confirmed cases. Get AI-generated clinical analysis — all in a browser, no GPU required.**

⚠️ _Research prototype only. Not a clinical diagnostic tool. Not for medical decision-making._

</div>

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement](#2-problem-statement)
3. [Thought Process & Design Rationale](#3-thought-process--design-rationale)
4. [Goals & Success Metrics](#4-goals--success-metrics)
5. [Target Users](#5-target-users)
6. [Competitive Landscape](#6-competitive-landscape)
7. [System Architecture](#7-system-architecture)
8. [Feature Specifications](#8-feature-specifications)
9. [UI/UX Description](#9-uiux-description)
10. [Technical Implementation Guide](#10-technical-implementation-guide)
11. [Dataset Guide](#11-dataset-guide)
12. [Scope](#12-scope)
13. [Risks & Mitigations](#13-risks--mitigations)
14. [Ethical Considerations](#14-ethical-considerations)
15. [Stretch Goals](#15-stretch-goals)
16. [Post-Hackathon Roadmap](#16-post-hackathon-roadmap)
17. [Demo Script](#17-demo-script)
18. [Quick Start](#18-quick-start)
19. [Appendix & Glossary](#19-appendix--glossary)

---

## 1. Executive Summary

PathLens AI is a browser-based assistive pathology intelligence platform built for one purpose: **give any clinician, student, or researcher a meaningful AI-powered second opinion on a histopathology image — instantly, on a CPU, with no infrastructure.**

The system operates in two complementary layers:

1. **Retrieval layer** — A pre-built FAISS vector database of labeled pathology patches, embedded using CONCH (or PLIP as fallback). When a new image is uploaded, it is embedded and the top-5 most visually similar confirmed cases are returned with similarity scores and labels.

2. **Analysis layer** — MedGemma 4B receives the uploaded image plus the retrieved case context and generates a structured natural-language report: tissue classification, key morphological findings, and recommended next steps.

### The Pitch in One Sentence

> _PathLens AI turns a single pathology image into a clinically-grounded second opinion by combining state-of-the-art vision embeddings with LLM analysis — running entirely on CPU in a browser._

---

## 2. Problem Statement

### 2.1 The Clinical Gap

Pathology is the cornerstone of cancer diagnosis. Nearly every cancer diagnosis passes through a pathologist. Yet the field faces severe structural challenges:

- **Global pathologist shortage** — The WHO estimates a deficit of 100,000+ pathologists, particularly in low-to-middle income countries.
- **High inter-observer variability** — Diagnosis of rare cancer subtypes can vary significantly even among experienced pathologists.
- **Knowledge bottleneck** — Pattern recognition in pathology is built from decades of case exposure — a resource that cannot be easily transferred or scaled.
- **Slow second opinions** — Routing a slide to a specialist at another institution takes days to weeks.

### 2.2 The Opportunity

Two converging technologies make this moment the right time to build:

1. **Pathology-specific vision-language models** (CONCH, PLIP) can encode histopathology images into high-dimensional embeddings that cluster meaningfully by tissue type and cancer subtype — enabling similarity search at scale.

2. **Medically fine-tuned LLMs** (MedGemma) can generate coherent, structured clinical text from image input, grounded in retrieved case context rather than hallucinating from memory alone.

### 2.3 Core Problem Statement

> Pathologists lack instant access to visually similar confirmed cases at the point of analysis. PathLens AI solves this by pairing a similarity search engine with an LLM analysis layer — reducing cognitive load and improving diagnostic confidence for difficult or rare cases.

---

## 3. Thought Process & Design Rationale

This section documents the reasoning behind every major technical and product decision.

### 3.1 Why Retrieval-Augmented Analysis (Not Just LLM)?

The original instinct — PLIP for retrieval + MedGemma for analysis — is architecturally correct, and here is why retrieval must come first:

- **Grounding reduces hallucination.** An LLM generating analysis cold (from image alone) with no confirmed context is prone to fabrication. Providing "here are 5 confirmed similar cases with labels" dramatically anchors the output.
- **Retrieval is explainable.** Judges and clinicians can visually inspect the retrieved cases and intuitively validate whether they look similar. This creates trust that a raw LLM output cannot.
- **Separation of concerns.** The vision encoder handles visual similarity; the LLM handles language reasoning. Each component can be independently improved or swapped.

### 3.2 Why CONCH Over PLIP?

PLIP is the accessible starting point — but CONCH is the right target:

| Dimension | PLIP | CONCH |
|---|---|---|
| Training data | 208K pairs (Twitter) | 1.17M pairs (PubMed) |
| Data quality | Social media posts | Peer-reviewed literature |
| Classification performance | Baseline | +10.7% over PLIP |
| Rare cancer handling | Weak | Significantly better |
| Code interface | CLIP-style | CLIP-style (drop-in swap) |
| HuggingFace access | Public, instant | Requires brief access request |

> **Fallback plan:** If CONCH access is pending at demo time, PLIP is a zero-code swap (`vinid/plip` → `MahmoodLab/conch`). The architecture is identical.

### 3.3 Why MedGemma 4B (Not 27B)?

| Factor | 4B | 27B |
|---|---|---|
| VRAM required | ~8GB (or CPU-feasible) | ~40GB |
| CPU inference | Slow but usable (~60-90s) | Not feasible |
| Output quality for structured tasks | Sufficient | Better |
| Demo reliability | High | Low (OOM risk) |
| Swap effort if GPU available | Single model ID change | — |

> The 4B model produces coherent, structured clinical output for the three-section report format. 27B would be a deployment risk on CPU.

### 3.4 Why FAISS Over Other Vector Databases?

Several vector DBs exist (Pinecone, ChromaDB, Weaviate, Qdrant). FAISS was chosen because:

- Runs **entirely in-memory** with no server process — ideal for a solo hackathon build.
- `IndexFlatIP` (inner product on normalized vectors = cosine similarity) requires zero configuration.
- Index files are serialized to disk and load in milliseconds at startup.
- It is the de facto standard for academic ML demos — judges will recognize it.
- `faiss-cpu` installs with a single pip command.

### 3.5 Why Multiple Public Datasets?

Using only one dataset (e.g., PatchCamelyon) limits the demo to one cancer type. Using multiple datasets:

- Demonstrates the system works for **general pathology**, not just breast cancer.
- Creates a richer retrieval database with diverse tissue morphologies.
- Allows the demo to show correct retrieval across cancer types, which is more compelling.

### 3.6 Why Pre-Build the Database Offline?

Building the FAISS index requires embedding thousands of images — a slow process on CPU (~10-20 minutes). This must **never happen during the demo**. The strategy:

1. Run `build_db.py` once, offline, before the hackathon presentation.
2. Commit `pathology_db.faiss` and `metadata.json` to the repo (or host on HuggingFace Hub).
3. The web app loads these static files at startup. Zero embedding computation at demo time.

---

## 4. Goals & Success Metrics

### 4.1 Primary Goals

1. Demonstrate a working end-to-end pathology AI pipeline in a browser — upload image → get similar cases → get AI analysis.
2. Showcase the state-of-the-art model stack (CONCH/PLIP + FAISS + MedGemma) in a cohesive, explainable UI.
3. Communicate clinical value clearly to non-technical judges through UI copy, tooltips, and output framing.
4. Run on CPU only — no GPU dependency, ensuring demo reliability in any environment.
5. Tell a compelling story about the clinical problem being solved.

### 4.2 Hackathon Demo Success Metrics

| Metric | Target |
|---|---|
| Image upload → results displayed | < 30 seconds (retrieval only); < 120s (with analysis) |
| Similar cases returned | Top 5 with similarity scores and labels |
| AI analysis output | 3 structured sections: tissue type, findings, recommendation |
| Demo stability | Zero crashes during live walkthrough |
| Judge comprehension | Non-technical judges understand output without explanation |
| Codebase clarity | Walkable in a 5-minute Q&A |

---

## 5. Target Users

### 5.1 Primary User (Hackathon Context): Judges

The primary user for this prototype is the hackathon judge — who may be a technical evaluator, clinician, product person, or investor. The product must:

- Communicate its value proposition within **60 seconds** of being seen.
- Produce readable, structured output without requiring medical training to appreciate.
- Look polished enough that judges believe it could become a real product.

### 5.2 Secondary Users (Post-Hackathon Vision)

| User Type | Use Case |
|---|---|
| **Pathologist** | Upload a difficult or rare slide, retrieve confirmed similar cases, get AI impression before sign-out. |
| **Medical student / resident** | Learning tool — upload unknown slides and compare against labeled database to build pattern recognition. |
| **Researcher** | Explore latent space of pathology embeddings; use similarity search for dataset curation or cohort building. |
| **Clinician in low-resource setting** | Access a second-opinion tool where specialist pathology consultation is unavailable or delayed. |

---

## 6. Competitive Landscape

Understanding existing tools helps judges contextualize the innovation in PathLens AI.

| Tool | What it does | Limitation vs. PathLens AI |
|---|---|---|
| **Paige AI** | FDA-cleared AI for prostate cancer detection on WSI | Proprietary, single cancer type, requires enterprise integration, no similarity search |
| **PathAI** | AI-assisted pathology analysis for pharma | Not accessible to individual clinicians; no open demo |
| **QuPath** | Open-source pathology image analysis | No AI similarity search; no LLM analysis; desktop-only; requires technical expertise |
| **Google REMEDIS** | Research model for medical imaging | Research paper only — no product or interface |
| **HuggingFace PLIP demos** | Basic zero-shot classification notebooks | No retrieval, no UI, no LLM analysis layer |
| **PathLens AI** | Retrieval + LLM analysis, browser-based, CPU-feasible, open | ← This project |

**Key differentiator:** PathLens AI is the only tool combining (1) fast similarity retrieval from a labeled database, (2) LLM-generated structured analysis, (3) in a browser UI, (4) on CPU, (5) using open-source models accessible to anyone.

---

## 7. System Architecture

### 7.1 Layer Overview

```
[Browser Frontend]
        │  multipart image upload (POST /analyze)
        ▼
[FastAPI Backend]
        │
        ├─── [Vision Encoder: CONCH / PLIP]
        │         └── 512-dim normalized embedding vector
        │
        ├─── [FAISS Index (in-memory)]
        │         └── top-5 nearest neighbors + metadata
        │
        └─── [MedGemma 4B]
                  └── structured analysis (3 sections)
        │
        ▼
[JSON Response]  →  [Browser renders results]
```

### 7.2 Request Flow (Step by Step)

1. User uploads pathology image via browser drag-and-drop zone.
2. Frontend POSTs image to `POST /analyze` as multipart form data.
3. Backend preprocesses image (resize to 224×224, normalize).
4. CONCH/PLIP encodes image → 512-dim float32 vector, L2-normalized.
5. FAISS `IndexFlatIP` searches pre-built index → returns top-5 indices + scores.
6. Metadata lookup returns label, cancer type, source dataset for each neighbor.
7. MedGemma 4B receives: `[IMAGE] + structured prompt with 5 case labels + scores`.
8. MedGemma generates structured analysis (tissue type, findings, next steps).
9. Backend returns JSON: `{ similar_cases: [...], analysis: { ... } }`.
10. Frontend renders: image card grid for similar cases + formatted analysis panel.

### 7.3 Model Stack

| Component | Model | HuggingFace ID | CPU Feasible? |
|---|---|---|---|
| Vision Encoder (Primary) | CONCH | `MahmoodLab/conch` | Yes |
| Vision Encoder (Fallback) | PLIP | `vinid/plip` | Yes |
| LLM Analysis | MedGemma 4B | `google/medgemma-4b-it` | Yes (~60-90s) |
| Vector Search | FAISS | `faiss-cpu` | Yes (in-memory) |

### 7.4 Data Flow for Pre-Built Database (Offline)

```
[Public Datasets]
  PatchCamelyon  ──┐
  NCT-CRC-HE     ──┼──► [build_db.py] ──► CONCH/PLIP encoder
  TCGA patches   ──┘          │
                              ▼
                    [FAISS IndexFlatIP]
                              │
                    ┌─────────┴──────────┐
                    ▼                    ▼
            pathology_db.faiss     metadata.json
                    │
                    └──► loaded at FastAPI startup
```

---

## 8. Feature Specifications

### Feature 1: Image Upload

| Attribute | Detail |
|---|---|
| Accepted formats | JPG, PNG |
| Recommended size | 224×224 to 512×512 pixels |
| Upload method | Drag-and-drop zone + click-to-browse fallback |
| Preview | Thumbnail displayed immediately after selection |
| Validation | File type check; 10MB size limit; warning if < 100px |
| Error states | Invalid format, oversized file, upload failure with retry |

### Feature 2: Similar Case Retrieval

| Attribute | Detail |
|---|---|
| Results count | Top 5 by cosine similarity |
| Display format | Image card grid — label, cancer type, source dataset, similarity % |
| Score display | 0–100% similarity (cosine similarity, normalized) |
| Sorting | Descending by similarity score |
| Low-confidence warning | If top score < 50%, display: "Low confidence match — interpret with caution" |
| Null case | If index is empty or query fails, show graceful fallback message |

### Feature 3: AI Analysis

| Attribute | Detail |
|---|---|
| Model | MedGemma 4B (`google/medgemma-4b-it`) |
| Context provided | Query image + top-5 case labels and scores as structured prompt |
| Output structure | **Section 1:** Likely Tissue Classification · **Section 2:** Key Findings · **Section 3:** Recommended Next Steps |
| Tone | Clinical but accessible — no unexplained jargon |
| Mandatory disclaimer | Always appended: _"This analysis is AI-generated and not a clinical diagnosis."_ |
| Latency | ~60–90s on CPU; progress indicator and status message shown |

### Feature 4: Database Build Script (Offline)

| Attribute | Detail |
|---|---|
| Script | `scripts/build_db.py` |
| Datasets | PatchCamelyon, NCT-CRC-HE-100K (loaded via HuggingFace `datasets`) |
| Sampling strategy | Balanced — 500 patches per label class |
| Embedding model | Same model used for query (CONCH or PLIP) |
| Index type | `faiss.IndexFlatIP` (exact search, inner product on normalized vectors) |
| Output | `backend/db/pathology_db.faiss` + `backend/db/metadata.json` |
| Estimated build time | ~10–20 min on CPU for 2,000 patches |

### Feature 5: Medical Disclaimer & Responsible AI Banner

| Attribute | Detail |
|---|---|
| Location | Persistent banner at top of page + appended to every AI analysis |
| Content | "PathLens AI is a research prototype. Outputs are not clinical diagnoses and should not be used for medical decision-making." |
| Rationale | Ethical requirement; also signals responsible AI awareness to judges |

---

## 9. UI/UX Description

The interface is a **single-page web app** with a clean, clinical aesthetic — three zones, no clutter.

```
┌─────────────────────────────────────────────────────────┐
│  ⚠️  Research Prototype — Not for clinical use           │  ← disclaimer banner
├─────────────────────────────────────────────────────────┤
│                                                         │
│   🔬 PathLens AI                    [About] [GitHub]    │  ← nav
│                                                         │
├──────────────────┬──────────────────────────────────────┤
│                  │                                      │
│  [ UPLOAD ZONE ] │   SIMILAR CASES                      │
│                  │   ┌──────┐ ┌──────┐ ┌──────┐        │
│  Drag & drop     │   │img 1 │ │img 2 │ │img 3 │        │
│  or click to     │   │ 94%  │ │ 88%  │ │ 81%  │        │
│  browse          │   │Adeno-│ │Adeno-│ │Normal│        │
│                  │   │carci.│ │carci.│ │colon │        │
│  [preview here]  │   └──────┘ └──────┘ └──────┘        │
│                  │   ┌──────┐ ┌──────┐                  │
│  [Analyze →]     │   │img 4 │ │img 5 │                  │
│                  │   │ 76%  │ │ 71%  │                  │
│                  │   │Serrat│ │Adeno-│                  │
│                  │   └──────┘ └──────┘                  │
├──────────────────┴──────────────────────────────────────┤
│  AI ANALYSIS                                            │
│                                                         │
│  🧬 Tissue Classification                               │
│  Likely colorectal adenocarcinoma epithelium...         │
│                                                         │
│  🔍 Key Findings                                        │
│  Irregular glandular structures with nuclear atypia...  │
│                                                         │
│  📋 Recommended Next Steps                              │
│  Consider IHC staining for CDX2 and CK20...            │
│                                                         │
│  ⚠️ This analysis is AI-generated and not a diagnosis.  │
└─────────────────────────────────────────────────────────┘
```

**Design principles:**
- White/light gray background. Clinical blue accent (`#1A56A0`). No decorative elements.
- Similarity scores shown as percentage badges — green > 80%, yellow 50–80%, red < 50%.
- Analysis sections use distinct icons and clear headers — readable at a glance.
- Loading state: spinner + `"Searching database..."` → `"Generating analysis..."` messages.
- Mobile layout: stacked single column (not a priority but should not break entirely).

---

## 10. Technical Implementation Guide

### 10.1 Project Structure

```
pathlens/
├── backend/
│   ├── main.py              # FastAPI app — serves frontend + /analyze endpoint
│   ├── encoder.py           # CONCH/PLIP image embedding logic
│   ├── retrieval.py         # FAISS load + search logic
│   ├── analysis.py          # MedGemma inference + prompt template
│   └── db/
│       ├── pathology_db.faiss
│       └── metadata.json
├── frontend/
│   ├── index.html
│   ├── app.js
│   └── styles.css
├── scripts/
│   ├── build_db.py          # One-time offline DB builder
│   └── precache_demo.py     # Pre-run analysis on demo images, cache results
├── requirements.txt
├── .env.example
└── README.md
```

### 10.2 Key Dependencies

```txt
# requirements.txt
transformers>=4.40.0
torch                        # CPU build: pip install torch --index-url https://download.pytorch.org/whl/cpu
faiss-cpu
fastapi
uvicorn
datasets
pillow
numpy
python-multipart             # FastAPI file upload
huggingface_hub
```

### 10.3 encoder.py

```python
from transformers import CLIPProcessor, CLIPModel
import torch
from PIL import Image

MODEL_ID = "vinid/plip"  # swap to "MahmoodLab/conch" when access is approved

model = CLIPModel.from_pretrained(MODEL_ID)
processor = CLIPProcessor.from_pretrained(MODEL_ID)
model.eval()

def embed_image(image: Image.Image) -> list[float]:
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().numpy().astype("float32")
```

### 10.4 retrieval.py

```python
import faiss
import json
import numpy as np

index = faiss.read_index("backend/db/pathology_db.faiss")
with open("backend/db/metadata.json") as f:
    metadata = json.load(f)

def find_similar(embedding: list[float], top_k: int = 5) -> list[dict]:
    query = np.array([embedding], dtype="float32")
    scores, indices = index.search(query, top_k)
    return [
        {
            "rank": i + 1,
            "similarity": round(float(scores[0][i]) * 100, 1),
            "label": metadata[int(indices[0][i])]["label"],
            "cancer_type": metadata[int(indices[0][i])]["cancer_type"],
            "source": metadata[int(indices[0][i])]["source"],
        }
        for i in range(top_k)
    ]
```

### 10.5 analysis.py — MedGemma Prompt Template

```python
from transformers import AutoProcessor, AutoModelForImageTextToText
import torch
from PIL import Image

MEDGEMMA_ID = "google/medgemma-4b-it"

med_processor = AutoProcessor.from_pretrained(MEDGEMMA_ID)
med_model = AutoModelForImageTextToText.from_pretrained(
    MEDGEMMA_ID, torch_dtype=torch.float32  # float32 for CPU
)
med_model.eval()

def build_prompt(similar_cases: list[dict]) -> str:
    case_lines = "\n".join([
        f"{c['rank']}. {c['label']} ({c['cancer_type']}) — similarity: {c['similarity']}%"
        for c in similar_cases
    ])
    return f"""You are an expert pathology AI assistant. Analyze the provided histopathology image.

The 5 most visually similar cases from our confirmed pathology database are:
{case_lines}

Provide a structured analysis with exactly three sections:

**Tissue Classification**: Most likely tissue type and any notable subtypes.
**Key Findings**: Specific morphological observations of clinical relevance.
**Recommended Next Steps**: What a pathologist should consider next.

End with exactly: "Note: This analysis is AI-generated and not a clinical diagnosis. Always consult a qualified pathologist."
"""

def analyze(image: Image.Image, similar_cases: list[dict]) -> str:
    prompt = build_prompt(similar_cases)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt}
    ]}]
    inputs = med_processor.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    )
    with torch.no_grad():
        outputs = med_model.generate(**inputs, max_new_tokens=512)
    return med_processor.decode(outputs[0], skip_special_tokens=True)
```

### 10.6 main.py

```python
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from PIL import Image
import io
from encoder import embed_image
from retrieval import find_similar
from analysis import analyze

app = FastAPI()

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    embedding = embed_image(image)
    similar_cases = find_similar(embedding, top_k=5)
    analysis_text = analyze(image, similar_cases)
    return JSONResponse({
        "similar_cases": similar_cases,
        "analysis": analysis_text
    })

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
```

### 10.7 scripts/build_db.py

```python
import faiss, json, numpy as np, torch
from datasets import load_dataset
from transformers import CLIPProcessor, CLIPModel

MODEL_ID = "vinid/plip"
SAMPLES_PER_CLASS = 500

model = CLIPModel.from_pretrained(MODEL_ID)
processor = CLIPProcessor.from_pretrained(MODEL_ID)
model.eval()

def embed(image):
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        feat = model.get_image_features(**inputs)
    return (feat / feat.norm(dim=-1, keepdim=True)).squeeze().numpy().astype("float32")

embeddings, metadata = [], []

# PatchCamelyon
print("Loading PatchCamelyon...")
pcam = load_dataset("1aurent/PatchCamelyon", split="train")
label_map = {0: "Normal lymph node", 1: "Lymph node metastasis (breast)"}
for i, s in enumerate(pcam):
    if i >= SAMPLES_PER_CLASS * 2: break
    embeddings.append(embed(s["image"]))
    metadata.append({"label": label_map[s["label"]], "cancer_type": "Breast", "source": "PatchCamelyon"})
    if i % 100 == 0: print(f"  PCam: {i}")

# NCT-CRC-HE-100K
print("Loading NCT-CRC...")
nct = load_dataset("BioMedicalAI/NCT-CRC-HE-100K", split="train")
for i, s in enumerate(nct):
    if i >= SAMPLES_PER_CLASS * 9: break
    embeddings.append(embed(s["image"]))
    metadata.append({"label": s["label"], "cancer_type": "Colorectal", "source": "NCT-CRC"})
    if i % 100 == 0: print(f"  NCT-CRC: {i}")

# Build + save index
dim = len(embeddings[0])
index = faiss.IndexFlatIP(dim)
index.add(np.array(embeddings, dtype="float32"))
faiss.write_index(index, "backend/db/pathology_db.faiss")
with open("backend/db/metadata.json", "w") as f:
    json.dump(metadata, f)
print(f"Done. {index.ntotal} images indexed.")
```

---

## 11. Dataset Guide

### 11.1 Chosen Datasets & Why

| Dataset | Cancer Type | Size | Access | Why Use It |
|---|---|---|---|---|
| **PatchCamelyon (PCam)** | Breast (lymph node mets) | 327K patches | HuggingFace (public) | Binary labels, easy to load, widely cited benchmark |
| **NCT-CRC-HE-100K** | Colorectal | 100K patches, 9 classes | HuggingFace / Zenodo | High quality H&E, 9 tissue classes = excellent diversity |
| **TCGA-NSCLC / BRCA patches** | Lung / Breast | Variable | GDC Portal (free account) | Gold-standard labels, multi-cancer coverage |
| **CAMELYON16/17** | Breast (WSI metastasis) | Full WSIs | Grand Challenge (registration) | Pre-extracted patch sets available |

### 11.2 How to Access Each Dataset

**PatchCamelyon** — No account needed:
```python
from datasets import load_dataset
ds = load_dataset("1aurent/PatchCamelyon", split="train")
```

**NCT-CRC-HE-100K** — No account needed:
```python
ds = load_dataset("BioMedicalAI/NCT-CRC-HE-100K", split="train")
# Or download from Zenodo: https://doi.org/10.5281/zenodo.1214456
```

**TCGA patches** — Free GDC account required:
- Register at [portal.gdc.cancer.gov](https://portal.gdc.cancer.gov)
- Search HuggingFace for pre-extracted patch sets: `TCGA-NSCLC-patches`

**CAMELYON16/17** — Registration required:
- [camelyon16.grand-challenge.org](https://camelyon16.grand-challenge.org)

### 11.3 Recommended Sampling Strategy

For the hackathon demo, **balanced sampling** is critical — an unbalanced database biases retrieval toward over-represented classes.

```
Target total: ~2,000–3,000 patches
  PCam:    500 normal + 500 metastasis          = 1,000
  NCT-CRC: ~55 patches per class × 9 classes   =   500
  TCGA:    250 LUAD + 250 LUSC (if accessible)  =   500
                                          Total = ~2,000
```

### 11.4 Where the Database Lives

```
backend/db/
├── pathology_db.faiss    # FAISS index (pre-built offline, committed to repo)
└── metadata.json         # [{label, cancer_type, source}, ...]
```

These files are generated once by `scripts/build_db.py` and committed to the repo (or hosted on HuggingFace Hub as a dataset). They are loaded into memory when FastAPI starts — zero embedding computation at demo time.

---

## 12. Scope

### ✅ In Scope

**Core Pipeline**
- Image upload interface (JPG/PNG, pathology patch format)
- CONCH or PLIP vision encoder for query image embedding
- FAISS similarity search against pre-built multi-dataset index
- Top-5 similar case retrieval with similarity scores and labels
- MedGemma 4B multimodal analysis with retrieved cases as context
- Structured 3-section output: tissue classification, key findings, recommended follow-up

**Database**
- Pre-built FAISS index from PatchCamelyon + NCT-CRC-HE-100K (minimum 1,000 patches)
- Balanced class sampling across cancer types
- Metadata store: label, cancer type, source dataset per entry

**Frontend**
- Single-page web app (HTML/CSS/JS or React + Tailwind)
- Drag-and-drop image upload zone
- Visual display of top-5 similar cases as image cards with label and score
- AI analysis panel with structured sections
- Loading states and error handling for CPU-bound latency
- Medical disclaimer banner (non-diagnostic, research only)

**Backend**
- FastAPI backend
- Single `POST /analyze` endpoint accepting image upload
- Returns: similar cases array + AI analysis text
- FAISS index loaded at startup, kept in memory
- Frontend served as static files from same FastAPI process

---

### ❌ Not In Scope

**Clinical & Regulatory**
- FDA/CE regulatory compliance or clinical validation
- HIPAA compliance, PHI handling, or de-identification pipelines
- Integration with hospital PACS, LIS, or EHR systems
- Whole-slide image (WSI) processing — patch-level only
- Quantitative grading systems (Gleason score, TNM staging, Ki-67)

**ML & Data**
- Fine-tuning or training models from scratch — inference only
- Custom dataset ingestion beyond the four listed public datasets
- Uncertainty quantification or confidence calibration
- Explainability maps (GradCAM, attention visualization) — stretch goal only
- Multi-instance learning or whole-slide inference

**Product & Infrastructure**
- User authentication or multi-user support
- Case history, saved results, or session persistence
- GPU-accelerated inference or cloud ML endpoints
- Internationalization or multi-language support
- Real-time collaboration or sharing features
- Mobile-optimized responsive design

---

## 13. Risks & Mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| CONCH access not approved in time | Medium | Fall back to PLIP — identical code interface. Document the intended upgrade in the demo. |
| MedGemma too slow on CPU for live demo | **High** | **Pre-run analysis on all demo images and cache JSON results.** Show live run only if time permits. |
| FAISS index build takes too long | Medium | Reduce to 500 total patches for the demo DB. 500 patches ≈ 2–3 min on CPU. |
| MedGemma access restricted on HuggingFace | Low-Medium | Use Claude API (`claude-sonnet-4-20250514`) as LLM fallback with the same prompt template. |
| Retrieved cases look irrelevant | Low | Use balanced sampling. Normalize all vectors. Use `IndexFlatIP` not `IndexFlatL2`. |
| Frontend/backend CORS or port issues | Low | Serve frontend as static files from FastAPI — single process, no CORS. |
| Demo images not representative | Medium | Pre-select 3–5 demo images from the same dataset distribution as the DB. Document expected output for each. |

---

## 14. Ethical Considerations

This section is non-negotiable for any AI system in a clinical domain — and signals to judges that the team has thought beyond the technical demo.

### 14.1 Non-Diagnostic Framing

PathLens AI is explicitly a **research prototype** and an **assistive tool**. Every output includes a mandatory disclaimer. UI copy consistently frames the system as a "second opinion engine" and "pattern recognition aid" — never as a replacement for pathologist judgment.

### 14.2 Dataset Bias

The public datasets used (PatchCamelyon, NCT-CRC) were collected primarily from Western academic medical centers. This introduces potential demographic and staining protocol biases. Retrieval results may be less reliable for tissue from underrepresented populations or slides stained with non-standard protocols.

**Mitigation:** UI communicates dataset provenance and coverage limitations. Future work includes diverse, multi-institutional datasets.

### 14.3 Hallucination Risk in LLM Output

MedGemma can generate plausible-sounding but incorrect clinical statements. Mitigations applied:

- Retrieval-augmented prompting grounds the LLM in confirmed case labels.
- Structured output format reduces free-form hallucination.
- Mandatory disclaimer on every response.
- The system describes — it does not diagnose.

### 14.4 Misuse Risk

A tool that looks clinical could be misused by a patient or non-expert as a substitute for professional diagnosis.

**Mitigation:** Prominent, non-dismissible disclaimer banner. UI copy never uses the word "diagnosis" confirmatorily. Post-hackathon: access controls and institutional deployment model.

### 14.5 Data Privacy

The prototype does not store uploaded images. All processing is in-memory and discarded after the response is returned. No user data is logged or persisted.

---

## 15. Stretch Goals (Time Permitting)

- **Attention heatmap** — Overlay a GradCAM or attention map on the query image showing which tissue regions drove the similarity match.
- **Text-to-image search** — Type a natural language description (e.g., _"adenocarcinoma with mucin production"_) and retrieve visually matching cases — enabled natively by CONCH/PLIP's shared embedding space.
- **Confidence gauge** — Visual indicator based on the spread of top-5 similarity scores (tight cluster = high confidence; wide spread = uncertain).
- **Case comparison view** — Side-by-side display of query image and most similar retrieved case with zoom.
- **Export report** — Download a PDF summary of the analysis for judges to take away.
- **Demo dataset selector** — Let judges choose "breast", "colorectal", or "lung" to show cancer-type-specific retrieval live.

---

## 16. Post-Hackathon Roadmap

| Phase | Timeline | Key Milestones |
|---|---|---|
| **Phase 1: Validation** | Month 1–2 | Recruit pathologist advisors; validate retrieval accuracy on TCGA held-out set; IRB protocol for pilot. |
| **Phase 2: WSI Support** | Month 3–5 | Implement patch extraction pipeline from whole-slide images; tile-level inference; slide-level aggregation. |
| **Phase 3: Institutional Pilot** | Month 6–9 | Deploy at one academic medical center; collect feedback; measure diagnostic concordance vs. pathologist ground truth. |
| **Phase 4: Regulatory Pathway** | Month 10+ | 510(k) pre-submission meeting with FDA; clinical validation study design; HIPAA-compliant infrastructure. |
| **Phase 5: Scale** | Year 2+ | Multi-institutional deployment; rare cancer focus; low-resource country access program. |

---

## 17. Demo Script

_Use this as talking points when walking judges through the prototype._

### Opening (30 seconds)
> "Every cancer diagnosis passes through a pathologist. But there's a global shortage of over 100,000 pathologists, and the pattern recognition required takes decades to build. PathLens AI gives any clinician instant access to visually similar confirmed cases — plus an AI-generated analysis — in under 30 seconds."

### Step 1: Upload (30 seconds)
> "I'll drag in this H&E patch from a colorectal biopsy. The system preprocesses it and encodes it using CONCH — a vision model trained on over a million pathology image-text pairs from peer-reviewed literature."

### Step 2: Show Retrieval (45 seconds)
> "Instantly, we get the 5 most similar cases from our database — all colorectal adenocarcinoma, similarity scores above 85%. This is cosine similarity in a 512-dimensional embedding space. Our database has patches from PatchCamelyon and NCT-CRC-HE, covering breast and colorectal cancers."

### Step 3: Show Analysis (45 seconds)
> "The analysis layer — MedGemma 4B, Google's medically fine-tuned language model — receives the image plus these 5 case labels as context. It generates a structured report: tissue classification, morphological findings, and recommended next steps. Notice it recommends IHC staining — that's a real clinical next step for this tissue type."

### Closing (30 seconds)
> "PathLens AI runs entirely on CPU. No GPU, no cloud. It's open-source, uses publicly accessible models, and is deployable in low-resource settings where specialist pathologists are scarce. The architecture is cancer-type agnostic — we demonstrated colorectal today, but breast and lung are in the same database."

### Anticipated Judge Questions

| Question | Answer |
|---|---|
| "Is this FDA cleared?" | No — research prototype. Post-hackathon path would be 510(k) as a Computer-Aided Detection device. |
| "How accurate is it?" | CONCH achieves +10.7% classification accuracy over PLIP on benchmarks. We haven't run our own clinical validation — that's Phase 1. |
| "What if the LLM hallucinates?" | Retrieval-augmented prompting grounds output in confirmed cases. Every response carries a mandatory disclaimer. The system describes — it doesn't diagnose. |
| "Why not GPT-4o?" | MedGemma is specifically fine-tuned on medical literature and pathology tasks. It's also open-source and deployable locally — important for hospital data privacy. |
| "How big is the database?" | Demo DB: ~2,000 patches. Production would have millions from institutional slide archives. |
| "Could this work in the Philippines?" | Yes — that's exactly the use case. CPU-only, browser-based, no enterprise infrastructure required. |

---

## 18. Quick Start

### Prerequisites

- Python 3.10+
- HuggingFace account with access to:
  - `google/medgemma-4b-it` — accept terms at [hf.co/google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it)
  - `MahmoodLab/conch` — request access at [hf.co/MahmoodLab/conch](https://huggingface.co/MahmoodLab/conch) _(optional — PLIP works without any request)_

### 1. Clone & Install

```bash
git clone https://github.com/your-username/pathlens-ai
cd pathlens-ai

# Install CPU-only torch first (smaller download)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
pip install -r requirements.txt
```

### 2. Set HuggingFace Token

```bash
cp .env.example .env
# Edit .env: HF_TOKEN=hf_your_token_here
huggingface-cli login  # or set HF_TOKEN env var
```

### 3. Build the Database _(one-time, run offline before demo)_

```bash
python scripts/build_db.py
# Takes ~10-20 min on CPU
# Outputs:
#   backend/db/pathology_db.faiss
#   backend/db/metadata.json
```

### 4. Run the App

```bash
cd backend
uvicorn main:app --reload --port 8000
# Open http://localhost:8000
```

### 5. Pre-cache Demo Results _(strongly recommended before live demo)_

```bash
python scripts/precache_demo.py --images demo_images/
# Saves JSON results for each demo image so the live demo is instant
```

---

## 19. Appendix & Glossary

### Model Access URLs

| Model | URL | Access Type |
|---|---|---|
| PLIP | [huggingface.co/vinid/plip](https://huggingface.co/vinid/plip) | Public, instant |
| CONCH | [huggingface.co/MahmoodLab/conch](https://huggingface.co/MahmoodLab/conch) | Access request (24–48h) |
| MedGemma 4B | [huggingface.co/google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it) | Terms acceptance (instant) |

### Glossary

| Term | Definition |
|---|---|
| **H&E** | Hematoxylin and Eosin — the standard stain used in histopathology. Purple nuclei, pink cytoplasm. |
| **FAISS** | Facebook AI Similarity Search — a library for efficient vector similarity search in high-dimensional spaces. |
| **Embedding** | A high-dimensional numerical vector representation of an image or text. CONCH/PLIP produce 512-dim embeddings. |
| **Cosine Similarity** | Similarity based on the angle between two vectors. 1.0 = identical, 0.0 = orthogonal. |
| **RAG** | Retrieval-Augmented Generation — grounding LLM output with retrieved context. PathLens AI uses pathology case retrieval as its RAG source. |
| **CONCH** | CONtrastive learning from Captions for Histopathology — vision-language model from Harvard's Mahmood Lab, trained on 1.17M PubMed pairs. |
| **PLIP** | Pathology Language Image Pre-Training — CLIP-based model trained on 208K pathology Twitter posts. |
| **MedGemma** | Google's medically fine-tuned Gemma model. 4B variant used here for CPU-feasible multimodal inference. |
| **WSI** | Whole Slide Image — a high-resolution digital scan of an entire tissue section. Out of scope for this prototype. |
| **TCGA** | The Cancer Genome Atlas — public NIH repository of cancer genomic and histopathology data. |
| **PCam** | PatchCamelyon — benchmark dataset of 327K lymph node histopathology patches. |
| **NCT-CRC** | NCT-CRC-HE-100K — 100K colorectal cancer H&E patches across 9 tissue classes. |
| **IndexFlatIP** | FAISS index using exact inner product search. On L2-normalized vectors, equals cosine similarity. |
| **IHC** | Immunohistochemistry — a staining technique used to confirm tissue type or cancer subtype after H&E review. |

---

<div align="center">

**PathLens AI** · PRD v1.0 · March 2026 · Solo Developer Prototype

_Built for a hackathon. Designed for the real world._

</div>
