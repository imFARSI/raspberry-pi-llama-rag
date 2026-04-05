#!/usr/bin/env python3
"""
Step 2: Build a FAISS vector index from the text chunks.

Usage:
    python src/build_index.py

Reads:   data/chunks.json
Writes:  data/robotics.index        (FAISS index)
         data/chunks_metadata.json   (chunk metadata for retrieval)
"""
import json
import sys
import time
from pathlib import Path

# Ensure src/ is on the path so this script works from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import (
    CHUNKS_FILE,
    FAISS_INDEX_FILE,
    FAISS_METADATA_FILE,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSION,
)


def load_chunks() -> list[dict]:
    """Load chunks from the JSON file created by pdf_to_chunks.py."""
    if not CHUNKS_FILE.exists():
        print(f"❌ Chunks file not found: {CHUNKS_FILE}")
        print("   Run 'python src/pdf_to_chunks.py' first.")
        sys.exit(1)

    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def build_embeddings(chunks: list[dict], model_name: str) -> np.ndarray:
    """Generate embeddings for all chunk texts."""
    print(f"🧠 Loading embedding model: {model_name}")
    start = time.time()
    model = SentenceTransformer(model_name)
    load_time = time.time() - start
    print(f"   Model loaded in {load_time:.2f}s")

    texts = [chunk["text"] for chunk in chunks]
    print(f"📐 Encoding {len(texts)} chunks...")

    start = time.time()
    # Encode in batches to keep memory low on Pi
    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True,  # L2 normalize for cosine similarity via inner product
    )
    encode_time = time.time() - start
    print(f"   Encoded in {encode_time:.2f}s "
          f"({len(texts) / encode_time:.1f} chunks/sec)")

    return np.array(embeddings, dtype=np.float32)


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Build a FAISS flat inner-product index (cosine sim with normalized vecs)."""
    dimension = embeddings.shape[1]
    assert dimension == EMBEDDING_DIMENSION, (
        f"Embedding dimension mismatch: got {dimension}, expected {EMBEDDING_DIMENSION}"
    )

    print(f"🔨 Building FAISS index (dim={dimension}, n={embeddings.shape[0]})")
    index = faiss.IndexFlatIP(dimension)  # inner product = cosine for normalized vectors
    index.add(embeddings)
    print(f"   Index built with {index.ntotal} vectors")
    return index


def main():
    # Load chunks
    chunks = load_chunks()
    print(f"📦 Loaded {len(chunks)} chunks from {CHUNKS_FILE}")

    # Build embeddings
    embeddings = build_embeddings(chunks, EMBEDDING_MODEL_NAME)

    # Build FAISS index
    index = build_faiss_index(embeddings)

    # Save index
    faiss.write_index(index, str(FAISS_INDEX_FILE))
    print(f"💾 FAISS index saved to {FAISS_INDEX_FILE}")

    # Save metadata (text + page info for retrieval)
    metadata = [
        {"id": c["id"], "text": c["text"], "page": c["page"]}
        for c in chunks
    ]
    with open(FAISS_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"💾 Metadata saved to {FAISS_METADATA_FILE}")

    # Quick sanity check: query the index with the first chunk
    print("\n🔍 Sanity check — querying index with first chunk embedding:")
    D, I = index.search(embeddings[:1], k=3)
    for rank, (dist, idx) in enumerate(zip(D[0], I[0])):
        print(f"   Rank {rank + 1}: chunk {idx} (score={dist:.4f}) "
              f"— page {chunks[idx]['page']}")
        print(f"     \"{chunks[idx]['text'][:100]}...\"")

    print("\n✅ Index build complete!")
    print(f"   Index size: {FAISS_INDEX_FILE.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
