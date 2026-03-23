#!/usr/bin/env python3
"""
Pre-compute /analyze JSON for demo images (fast live demo).

Usage (server must be running with DB built):
  uv run python scripts/precache_demo.py --input demo_images/ --output demo_cache/

Or call the pipeline in-process (no server):
  uv run python scripts/precache_demo.py --input demo_images/ --output demo_cache/ --local
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache PathLens /analyze responses for demo images.")
    p.add_argument("--input", type=Path, required=True, help="Folder of JPG/PNG images")
    p.add_argument("--output", type=Path, required=True, help="Folder to write JSON results")
    p.add_argument("--base-url", default="http://127.0.0.1:8000", help="API base URL (HTTP mode)")
    p.add_argument(
        "--local",
        action="store_true",
        help="Run encoder + retrieval + analysis in-process (requires HF_TOKEN for MedGemma unless SKIP)",
    )
    return p.parse_args()


def run_http(client: httpx.Client, base: str, image_path: Path) -> dict:
    with open(image_path, "rb") as f:
        files = {"file": (image_path.name, f, "image/jpeg")}
        r = client.post(f"{base.rstrip('/')}/analyze", files=files, timeout=600.0)
    r.raise_for_status()
    return r.json()


def run_local(image_path: Path) -> dict:
    import io

    from PIL import Image

    from analysis import run_analysis
    from encoder import embed_image
    from retrieval import get_retrieval

    raw = image_path.read_bytes()
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    emb = embed_image(image)
    retr = get_retrieval()
    similar, low_conf = retr.find_similar(emb, top_k=5)
    analysis_text = run_analysis(image, similar)
    return {
        "similar_cases": similar,
        "analysis": analysis_text,
        "low_confidence_match": low_conf,
        "index_ready": retr.is_ready,
    }


def main() -> None:
    args = parse_args()
    inp = args.input.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png"}
    paths = sorted(p for p in inp.iterdir() if p.suffix.lower() in exts)
    if not paths:
        raise SystemExit(f"No images found in {inp}")

    if args.local:
        for p in paths:
            data = run_local(p)
            target = out / f"{p.stem}.json"
            target.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"Wrote {target}")
        return

    with httpx.Client() as client:
        for p in paths:
            data = run_http(client, args.base_url, p)
            target = out / f"{p.stem}.json"
            target.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"Wrote {target}")


if __name__ == "__main__":
    main()
