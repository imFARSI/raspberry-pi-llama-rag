#!/usr/bin/env python3
"""
Step 3: Query the RAG system — retrieve relevant chunks and generate answers.

Usage:
    python src/query_rag.py                     # interactive mode
    python src/query_rag.py --query "What is ..."  # single query mode

The script:
  1. Loads the FAISS index + metadata
  2. Loads the sentence-transformer model for query embedding
  3. Loads the LLaMA model
  4. For each query: retrieves top-k chunks → builds prompt → generates answer
"""
import argparse
import json
import sys
import time
from pathlib import Path

# Ensure src/ is on the path so this script works from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

import faiss
import numpy as np
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer

from config import (
    FAISS_INDEX_FILE,
    FAISS_METADATA_FILE,
    EMBEDDING_MODEL_NAME,
    LLAMA_MODEL_PATH,
    LLAMA_N_CTX,
    LLAMA_N_BATCH,
    LLAMA_N_THREADS,
    LLAMA_N_GPU_LAYERS,
    LLAMA_MAX_TOKENS,
    LLAMA_TEMPERATURE,
    LLAMA_TOP_P,
    LLAMA_REPEAT_PENALTY,
    TOP_K_CHUNKS,
    SYSTEM_PROMPT,
    RAG_PROMPT_TEMPLATE,
)


class RAGSystem:
    """Retrieval-Augmented Generation system for Raspberry Pi 5."""

    def __init__(self):
        self.index = None
        self.metadata = None
        self.embed_model = None
        self.llm = None
        self.timings = {}

    def load_index(self):
        """Load the FAISS index and chunk metadata."""
        print("📚 Loading FAISS index...")
        start = time.time()

        if not FAISS_INDEX_FILE.exists():
            print(f"❌ Index not found: {FAISS_INDEX_FILE}")
            print("   Run 'python src/build_index.py' first.")
            sys.exit(1)

        self.index = faiss.read_index(str(FAISS_INDEX_FILE))

        with open(FAISS_METADATA_FILE, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.timings["index_load"] = time.time() - start
        print(f"   Loaded {self.index.ntotal} vectors in {self.timings['index_load']:.2f}s")

    def load_embedding_model(self):
        """Load the sentence-transformer model for query encoding."""
        print(f"🧠 Loading embedding model: {EMBEDDING_MODEL_NAME}")
        start = time.time()
        self.embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.timings["embed_model_load"] = time.time() - start
        print(f"   Loaded in {self.timings['embed_model_load']:.2f}s")

    def load_llm(self):
        """Load the LLaMA model via llama-cpp-python."""
        print(f"🦙 Loading LLaMA model: {LLAMA_MODEL_PATH.name}")
        print(f"   (n_ctx={LLAMA_N_CTX}, n_threads={LLAMA_N_THREADS}, n_batch={LLAMA_N_BATCH})")

        if not LLAMA_MODEL_PATH.exists():
            print(f"❌ Model not found: {LLAMA_MODEL_PATH}")
            print("   Set LLAMA_MODEL_PATH env var or update src/config.py")
            sys.exit(1)

        start = time.time()
        self.llm = Llama(
            model_path=str(LLAMA_MODEL_PATH),
            n_ctx=LLAMA_N_CTX,
            n_batch=LLAMA_N_BATCH,
            n_threads=LLAMA_N_THREADS,
            n_gpu_layers=LLAMA_N_GPU_LAYERS,
            verbose=False,
        )
        self.timings["llm_load"] = time.time() - start
        print(f"   Model loaded in {self.timings['llm_load']:.2f}s")

    def retrieve(self, query: str, top_k: int = TOP_K_CHUNKS) -> tuple[list[dict], float]:
        """Retrieve the top-k most relevant chunks for a query."""
        start = time.time()

        # Encode the query
        query_embedding = self.embed_model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)

        # Search the FAISS index
        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.metadata):
                results.append({
                    "text": self.metadata[idx]["text"],
                    "page": self.metadata[idx]["page"],
                    "score": float(dist),
                })

        retrieval_time = time.time() - start
        return results, retrieval_time

    def generate(self, query: str, context_chunks: list[dict]) -> tuple[str, dict]:
        """Generate an answer using LLaMA with the retrieved context."""
        # Build the context string
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            context_parts.append(f"[Source: Page {chunk['page']}]\n{chunk['text']}")
        context = "\n\n".join(context_parts)

        # Format the prompt using LLaMA 3 instruct template
        prompt = RAG_PROMPT_TEMPLATE.format(
            system_prompt=SYSTEM_PROMPT,
            context=context,
            question=query,
        )

        # Generate
        start = time.time()
        response = self.llm(
            prompt,
            max_tokens=LLAMA_MAX_TOKENS,
            temperature=LLAMA_TEMPERATURE,
            top_p=LLAMA_TOP_P,
            repeat_penalty=LLAMA_REPEAT_PENALTY,
            stop=["<|eot_id|>", "<|end_of_text|>"],
            echo=False,
        )
        generation_time = time.time() - start

        answer = response["choices"][0]["text"].strip()
        usage = response.get("usage", {})

        stats = {
            "generation_time_s": generation_time,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "tokens_per_second": (
                usage.get("completion_tokens", 0) / generation_time
                if generation_time > 0 else 0
            ),
        }

        return answer, stats

    def query(self, question: str) -> dict:
        """Full RAG pipeline: retrieve → generate → return results."""
        print(f"\n{'='*60}")
        print(f"❓ Query: {question}")
        print(f"{'='*60}")

        # Retrieve
        chunks, retrieval_time = self.retrieve(question)
        print(f"\n🔍 Retrieved {len(chunks)} chunks in {retrieval_time*1000:.1f}ms:")
        for i, chunk in enumerate(chunks, 1):
            print(f"   [{i}] Page {chunk['page']} (score={chunk['score']:.4f})")
            print(f"       \"{chunk['text'][:80]}...\"")

        # Generate
        print(f"\n💬 Generating answer...")
        answer, stats = self.generate(question, chunks)

        print(f"\n📝 Answer:")
        print(f"   {answer}")
        print(f"\n⏱️  Stats:")
        print(f"   Retrieval: {retrieval_time*1000:.1f}ms")
        print(f"   Generation: {stats['generation_time_s']:.2f}s")
        print(f"   Tokens: {stats['prompt_tokens']} prompt + {stats['completion_tokens']} completion")
        print(f"   Speed: {stats['tokens_per_second']:.2f} tokens/sec")

        return {
            "question": question,
            "answer": answer,
            "chunks": chunks,
            "retrieval_time_ms": retrieval_time * 1000,
            "stats": stats,
        }


def interactive_mode(rag: RAGSystem):
    """Run an interactive query loop."""
    print("\n" + "="*60)
    print("🤖 RAG System Ready — Interactive Mode")
    print("   Type a question about robotics and press Enter.")
    print("   Type 'quit' or 'exit' to stop.")
    print("="*60)

    while True:
        try:
            question = input("\n📝 Your question: ").strip()
            if not question:
                continue
            if question.lower() in ("quit", "exit", "q"):
                print("👋 Goodbye!")
                break
            rag.query(question)
        except KeyboardInterrupt:
            print("\n👋 Interrupted. Goodbye!")
            break


def main():
    parser = argparse.ArgumentParser(description="Query the RAG system")
    parser.add_argument("--query", "-q", type=str, default=None,
                        help="Single query to run (omit for interactive mode)")
    args = parser.parse_args()

    # Initialize the RAG system
    rag = RAGSystem()
    rag.load_index()
    rag.load_embedding_model()
    rag.load_llm()

    if args.query:
        result = rag.query(args.query)
    else:
        interactive_mode(rag)


if __name__ == "__main__":
    main()
