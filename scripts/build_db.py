#!/usr/bin/env python3
"""
Offline FAISS index builder: PatchCamelyon + NCT-CRC-HE-100K, balanced sampling.
Run from repository root: uv run python scripts/build_db.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
from datasets import load_dataset
from dotenv import load_dotenv
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")
BACKEND_DIR = REPO_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from encoder import embed_image  # noqa: E402

PCAM_LABEL_MAP = {
    0: "Normal lymph node",
    1: "Lymph node metastasis (breast)",
}

# NCT-CRC-HE-100K class order (Kather et al.)
NCT_CLASS_NAMES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build PathLens FAISS DB + patch thumbnails.")
    p.add_argument(
        "--db-dir",
        type=Path,
        default=BACKEND_DIR / "db",
        help="Output directory (default: backend/db)",
    )
    p.add_argument("--pcam-per-label", type=int, default=500, help="Max patches per PCam label")
    p.add_argument("--nct-per-label", type=int, default=56, help="Max patches per NCT-CRC class")
    p.add_argument(
        "--pcam-dataset",
        default="1aurent/PatchCamelyon",
        help="HuggingFace dataset id for PatchCamelyon",
    )
    p.add_argument(
        "--nct-dataset",
        default="1aurent/NCT-CRC-HE",
        help="HuggingFace dataset id for NCT-CRC-HE-100K-style patches",
    )
    p.add_argument(
        "--nct-split",
        default="NCT_CRC_HE_100K",
        help="Split name (1aurent/NCT-CRC-HE uses NCT_CRC_HE_100K, not 'train')",
    )
    return p.parse_args()


def ensure_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def save_patch(patches_dir: Path, patch_id: str, image: Image.Image) -> None:
    patches_dir.mkdir(parents=True, exist_ok=True)
    path = patches_dir / f"{patch_id}.jpg"
    image.save(path, format="JPEG", quality=90)


def build_index(embeddings: list[np.ndarray]) -> faiss.IndexFlatIP:
    if not embeddings:
        raise SystemExit("No embeddings collected; aborting.")
    dim = int(embeddings[0].shape[0])
    mat = np.stack(embeddings, axis=0).astype("float32")
    index = faiss.IndexFlatIP(dim)
    index.add(mat)
    return index


def main() -> None:
    args = parse_args()
    db_dir = args.db_dir.resolve()
    patches_dir = db_dir / "patches"
    db_dir.mkdir(parents=True, exist_ok=True)

    embeddings: list[np.ndarray] = []
    metadata: list[dict] = []
    patch_seq = 0

    def next_patch_id() -> str:
        nonlocal patch_seq
        patch_seq += 1
        return f"{patch_seq:06d}"

    # --- PatchCamelyon ---
    counts_pcam: dict[int, int] = defaultdict(int)
    target_pcam = args.pcam_per_label
    print(f"Loading PatchCamelyon ({args.pcam_dataset}) streaming train split...")
    pcam = load_dataset(args.pcam_dataset, split="train", streaming=True)
    for i, row in enumerate(pcam):
        label = int(row["label"])
        if counts_pcam[label] >= target_pcam:
            if counts_pcam[0] >= target_pcam and counts_pcam[1] >= target_pcam:
                break
            continue
        img = ensure_rgb(row["image"])
        counts_pcam[label] += 1
        pid = next_patch_id()
        save_patch(patches_dir, pid, img)
        embeddings.append(embed_image(img))
        metadata.append(
            {
                "patch_id": pid,
                "label": PCAM_LABEL_MAP.get(label, str(label)),
                "cancer_type": "Breast",
                "source": "PatchCamelyon",
            }
        )
        if i % 500 == 0:
            print(f"  PCam i={i} label_counts={dict(counts_pcam)} total={len(metadata)}")
        if counts_pcam[0] >= target_pcam and counts_pcam[1] >= target_pcam:
            break

    print(f"PatchCamelyon done: {sum(counts_pcam.values())} patches, counts={dict(counts_pcam)}")

    # --- NCT-CRC ---
    counts_nct: dict[str, int] = defaultdict(int)
    per = args.nct_per_label
    print(f"Loading NCT-CRC ({args.nct_dataset}) split={args.nct_split!r} (streaming)...")
    nct = load_dataset(args.nct_dataset, split=args.nct_split, streaming=True)
    max_nct_iter = 600_000
    for i, row in enumerate(nct):
        if i >= max_nct_iter:
            print("NCT-CRC: max iterations reached before filling all classes; stopping.")
            break
        lr = row["label"]
        if isinstance(lr, int):
            lab = NCT_CLASS_NAMES[lr] if 0 <= lr < len(NCT_CLASS_NAMES) else str(lr)
        elif isinstance(lr, str) and lr.isdigit():
            li = int(lr)
            lab = NCT_CLASS_NAMES[li] if 0 <= li < len(NCT_CLASS_NAMES) else lr
        else:
            lab = str(lr)
        if counts_nct[lab] >= per:
            continue
        img = ensure_rgb(row["image"])
        counts_nct[lab] += 1
        pid = next_patch_id()
        save_patch(patches_dir, pid, img)
        embeddings.append(embed_image(img))
        metadata.append(
            {
                "patch_id": pid,
                "label": lab,
                "cancer_type": "Colorectal",
                "source": "NCT-CRC",
            }
        )
        if i % 2000 == 0:
            print(f"  NCT i={i} classes={len(counts_nct)} total_nct={sum(counts_nct.values())}")
        if len(counts_nct) >= 9 and all(c >= per for c in counts_nct.values()):
            break

    print(f"NCT-CRC done: {sum(counts_nct.values())} patches, per-class counts={dict(counts_nct)}")

    index = build_index(embeddings)
    index_path = db_dir / "pathology_db.faiss"
    meta_path = db_dir / "metadata.json"
    faiss.write_index(index, str(index_path))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=0)

    print(f"Wrote {index.ntotal} vectors to {index_path}")
    print(f"Wrote metadata ({len(metadata)} records) to {meta_path}")
    print(f"Patches under {patches_dir}")


if __name__ == "__main__":
    main()
