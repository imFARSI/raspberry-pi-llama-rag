#!/usr/bin/env python3
"""
Step 1: Extract text from robotics.pdf and split into overlapping chunks.

Usage:
    python src/pdf_to_chunks.py [--pdf /path/to/robotics.pdf]

Output:
    data/chunks.json — a JSON list of {"id", "text", "page", "chunk_index"} dicts
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# Ensure src/ is on the path so this script works from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fitz  # pymupdf

from config import (
    PDF_PATH,
    CHUNKS_FILE,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MIN_CHUNK_LENGTH,
)


def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """Extract text page-by-page from a PDF file."""
    doc = fitz.open(pdf_path)
    pages = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text("text")
        if text.strip():
            pages.append({"page": page_num + 1, "text": text})
    doc.close()
    return pages


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks by character count."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at a sentence boundary or newline
        if end < len(text):
            # Look for the last period, newline, or space within the chunk
            for sep in [". ", ".\n", "\n", " "]:
                last_sep = chunk.rfind(sep)
                if last_sep > chunk_size // 2:  # only break if past halfway
                    chunk = chunk[: last_sep + len(sep)]
                    end = start + len(chunk)
                    break

        chunks.append(chunk.strip())
        start = end - overlap

    return [c for c in chunks if len(c) >= MIN_CHUNK_LENGTH]


def process_pdf(pdf_path: str) -> list[dict]:
    """Full pipeline: PDF → pages → chunks with metadata."""
    print(f"📄 Reading PDF: {pdf_path}")
    start = time.time()
    pages = extract_text_from_pdf(pdf_path)
    print(f"   Extracted {len(pages)} pages in {time.time() - start:.2f}s")

    all_chunks = []
    chunk_id = 0
    for page_info in pages:
        page_chunks = chunk_text(
            page_info["text"], CHUNK_SIZE, CHUNK_OVERLAP
        )
        for i, chunk_text_str in enumerate(page_chunks):
            all_chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text_str,
                    "page": page_info["page"],
                    "chunk_index": i,
                }
            )
            chunk_id += 1

    print(f"   Created {len(all_chunks)} chunks "
          f"(avg {sum(len(c['text']) for c in all_chunks) / max(len(all_chunks), 1):.0f} chars)")
    return all_chunks


def main():
    parser = argparse.ArgumentParser(description="Extract and chunk a PDF for RAG")
    parser.add_argument("--pdf", type=str, default=str(PDF_PATH),
                        help="Path to the input PDF file")
    args = parser.parse_args()

    pdf_path = args.pdf
    if not os.path.exists(pdf_path):
        print(f"❌ PDF not found: {pdf_path}")
        print("   Make sure robotics.pdf is in ~/Downloads/ or pass --pdf /path/to/file.pdf")
        sys.exit(1)

    chunks = process_pdf(pdf_path)

    # Save chunks
    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"✅ Chunks saved to {CHUNKS_FILE}")
    print(f"   Total chunks: {len(chunks)}")

    # Show a preview
    if chunks:
        print(f"\n📋 Preview of first chunk (page {chunks[0]['page']}):")
        print(f"   {chunks[0]['text'][:200]}...")


if __name__ == "__main__":
    main()
