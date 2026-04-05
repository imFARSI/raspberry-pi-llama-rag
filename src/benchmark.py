#!/usr/bin/env python3
"""
Step 4: Comprehensive benchmarking of the RAG system on Raspberry Pi 5.

Measures:
  - Model load times (embedding model, LLaMA)
  - FAISS index load time
  - Retrieval latency per query
  - Token generation speed (tokens/sec)
  - RAM usage at each stage
  - End-to-end query latency

Usage:
    python src/benchmark.py

Output:
    results/benchmark_results.json
    results/benchmark_report.txt   (human-readable)
"""
import gc
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Ensure src/ is on the path so this script works from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import psutil
from tabulate import tabulate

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
    RESULTS_DIR,
)


# ──────────────────────────────────────────────
# Test queries about robotics
# ──────────────────────────────────────────────
BENCHMARK_QUERIES = [
    "What are the main components of a robot?",
    "How do sensors work in robotics?",
    "What is the difference between open-loop and closed-loop control?",
    "Explain kinematics in robotics.",
    "What are the applications of robots in manufacturing?",
]


def get_memory_usage_mb() -> dict:
    """Get current memory usage in MB."""
    process = psutil.Process(os.getpid())
    mem = process.memory_info()
    system_mem = psutil.virtual_memory()
    return {
        "process_rss_mb": mem.rss / (1024 * 1024),
        "process_vms_mb": mem.vms / (1024 * 1024),
        "system_total_mb": system_mem.total / (1024 * 1024),
        "system_available_mb": system_mem.available / (1024 * 1024),
        "system_used_percent": system_mem.percent,
    }


def benchmark_index_load():
    """Benchmark loading the FAISS index."""
    import faiss

    gc.collect()
    mem_before = get_memory_usage_mb()

    start = time.time()
    index = faiss.read_index(str(FAISS_INDEX_FILE))
    load_time = time.time() - start

    with open(FAISS_METADATA_FILE, "r") as f:
        metadata = json.load(f)

    mem_after = get_memory_usage_mb()

    result = {
        "index_load_time_s": load_time,
        "num_vectors": index.ntotal,
        "index_size_kb": FAISS_INDEX_FILE.stat().st_size / 1024,
        "ram_increase_mb": mem_after["process_rss_mb"] - mem_before["process_rss_mb"],
    }
    print(f"  📚 Index loaded: {load_time:.3f}s, {index.ntotal} vectors, "
          f"+{result['ram_increase_mb']:.1f} MB RAM")
    return index, metadata, result


def benchmark_embedding_model():
    """Benchmark loading the embedding model."""
    from sentence_transformers import SentenceTransformer

    gc.collect()
    mem_before = get_memory_usage_mb()

    start = time.time()
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    load_time = time.time() - start

    mem_after = get_memory_usage_mb()

    # Benchmark encoding speed
    test_texts = ["This is a test sentence for benchmarking."] * 10
    start = time.time()
    model.encode(test_texts, normalize_embeddings=True)
    encode_time = time.time() - start

    result = {
        "embed_model_load_time_s": load_time,
        "embed_model_name": EMBEDDING_MODEL_NAME,
        "encode_10_sentences_s": encode_time,
        "encode_speed_sentences_per_s": 10 / encode_time,
        "ram_increase_mb": mem_after["process_rss_mb"] - mem_before["process_rss_mb"],
    }
    print(f"  🧠 Embed model loaded: {load_time:.3f}s, +{result['ram_increase_mb']:.1f} MB RAM")
    print(f"     Encode speed: {result['encode_speed_sentences_per_s']:.1f} sentences/s")
    return model, result


def benchmark_llm_load():
    """Benchmark loading the LLaMA model."""
    from llama_cpp import Llama

    gc.collect()
    mem_before = get_memory_usage_mb()

    start = time.time()
    llm = Llama(
        model_path=str(LLAMA_MODEL_PATH),
        n_ctx=LLAMA_N_CTX,
        n_batch=LLAMA_N_BATCH,
        n_threads=LLAMA_N_THREADS,
        n_gpu_layers=LLAMA_N_GPU_LAYERS,
        verbose=False,
    )
    load_time = time.time() - start

    mem_after = get_memory_usage_mb()

    result = {
        "llm_load_time_s": load_time,
        "llm_model": LLAMA_MODEL_PATH.name,
        "llm_n_ctx": LLAMA_N_CTX,
        "llm_n_threads": LLAMA_N_THREADS,
        "ram_increase_mb": mem_after["process_rss_mb"] - mem_before["process_rss_mb"],
    }
    print(f"  🦙 LLaMA loaded: {load_time:.2f}s, +{result['ram_increase_mb']:.1f} MB RAM")
    return llm, result


def benchmark_retrieval(index, metadata, embed_model, queries):
    """Benchmark retrieval latency across multiple queries."""
    retrieval_times = []

    for query in queries:
        start = time.time()
        query_vec = embed_model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        D, I = index.search(query_vec, TOP_K_CHUNKS)
        retrieval_time = time.time() - start
        retrieval_times.append(retrieval_time)

    times_ms = [t * 1000 for t in retrieval_times]
    result = {
        "num_queries": len(queries),
        "retrieval_times_ms": times_ms,
        "avg_retrieval_ms": np.mean(times_ms),
        "min_retrieval_ms": np.min(times_ms),
        "max_retrieval_ms": np.max(times_ms),
        "p50_retrieval_ms": np.percentile(times_ms, 50),
        "p95_retrieval_ms": np.percentile(times_ms, 95),
    }
    print(f"  🔍 Retrieval: avg={result['avg_retrieval_ms']:.1f}ms, "
          f"p50={result['p50_retrieval_ms']:.1f}ms, p95={result['p95_retrieval_ms']:.1f}ms")
    return result


def benchmark_generation(llm, index, metadata, embed_model, queries):
    """Benchmark end-to-end RAG generation for each query."""
    results = []

    for i, query in enumerate(queries, 1):
        print(f"\n  📝 Query {i}/{len(queries)}: \"{query[:50]}...\"")

        # Retrieve
        retrieve_start = time.time()
        query_vec = embed_model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        D, I = index.search(query_vec, TOP_K_CHUNKS)
        retrieve_time = time.time() - retrieve_start

        # Build context
        context_parts = []
        for idx in I[0]:
            if idx < len(metadata):
                context_parts.append(
                    f"[Page {metadata[idx]['page']}]\n{metadata[idx]['text']}"
                )
        context = "\n\n".join(context_parts)

        prompt = RAG_PROMPT_TEMPLATE.format(
            system_prompt=SYSTEM_PROMPT,
            context=context,
            question=query,
        )

        # Generate
        gen_start = time.time()
        response = llm(
            prompt,
            max_tokens=LLAMA_MAX_TOKENS,
            temperature=LLAMA_TEMPERATURE,
            top_p=LLAMA_TOP_P,
            repeat_penalty=LLAMA_REPEAT_PENALTY,
            stop=["<|eot_id|>", "<|end_of_text|>"],
            echo=False,
        )
        gen_time = time.time() - gen_start

        usage = response.get("usage", {})
        completion_tokens = usage.get("completion_tokens", 0)
        prompt_tokens = usage.get("prompt_tokens", 0)
        answer = response["choices"][0]["text"].strip()

        tokens_per_sec = completion_tokens / gen_time if gen_time > 0 else 0
        total_time = retrieve_time + gen_time

        mem_now = get_memory_usage_mb()

        query_result = {
            "query": query,
            "answer": answer[:200] + ("..." if len(answer) > 200 else ""),
            "retrieval_time_ms": retrieve_time * 1000,
            "generation_time_s": gen_time,
            "total_time_s": total_time,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_per_second": tokens_per_sec,
            "ram_usage_mb": mem_now["process_rss_mb"],
            "system_ram_percent": mem_now["system_used_percent"],
        }
        results.append(query_result)

        print(f"     ⏱️  Retrieve: {retrieve_time*1000:.1f}ms | "
              f"Generate: {gen_time:.2f}s | "
              f"{tokens_per_sec:.2f} tok/s | "
              f"RAM: {mem_now['process_rss_mb']:.0f} MB ({mem_now['system_used_percent']:.0f}%)")
        print(f"     💬 {answer[:120]}...")

    return results


def generate_report(all_results: dict) -> str:
    """Generate a human-readable benchmark report."""
    lines = []
    lines.append("=" * 70)
    lines.append("   RAG BENCHMARK REPORT — Raspberry Pi 5 (8GB)")
    lines.append(f"   Date: {all_results['timestamp']}")
    lines.append("=" * 70)

    # System info
    lines.append("\n📋 SYSTEM INFO")
    si = all_results["system_info"]
    lines.append(f"   CPU: {si['cpu_count']} cores")
    lines.append(f"   RAM: {si['total_ram_mb']:.0f} MB total")
    lines.append(f"   Model: {all_results['llm_benchmark']['llm_model']}")

    # Load times
    lines.append("\n⏱️  LOAD TIMES")
    load_data = [
        ["FAISS Index", f"{all_results['index_benchmark']['index_load_time_s']:.3f}s"],
        ["Embedding Model", f"{all_results['embed_benchmark']['embed_model_load_time_s']:.3f}s"],
        ["LLaMA Model", f"{all_results['llm_benchmark']['llm_load_time_s']:.2f}s"],
    ]
    lines.append(tabulate(load_data, headers=["Component", "Load Time"], tablefmt="simple_outline"))

    # RAM usage
    lines.append("\n💾 RAM USAGE")
    ram_data = [
        ["FAISS Index", f"{all_results['index_benchmark']['ram_increase_mb']:.1f} MB"],
        ["Embedding Model", f"{all_results['embed_benchmark']['ram_increase_mb']:.1f} MB"],
        ["LLaMA Model", f"{all_results['llm_benchmark']['ram_increase_mb']:.1f} MB"],
    ]
    lines.append(tabulate(ram_data, headers=["Component", "RAM Increase"], tablefmt="simple_outline"))

    # Retrieval performance
    lines.append("\n🔍 RETRIEVAL PERFORMANCE")
    rb = all_results["retrieval_benchmark"]
    ret_data = [
        ["Average", f"{rb['avg_retrieval_ms']:.1f} ms"],
        ["Median (p50)", f"{rb['p50_retrieval_ms']:.1f} ms"],
        ["p95", f"{rb['p95_retrieval_ms']:.1f} ms"],
        ["Min", f"{rb['min_retrieval_ms']:.1f} ms"],
        ["Max", f"{rb['max_retrieval_ms']:.1f} ms"],
    ]
    lines.append(tabulate(ret_data, headers=["Metric", "Value"], tablefmt="simple_outline"))

    # Generation performance
    lines.append("\n💬 GENERATION PERFORMANCE")
    gen_results = all_results["generation_results"]
    if gen_results:
        gen_times = [r["generation_time_s"] for r in gen_results]
        tok_speeds = [r["tokens_per_second"] for r in gen_results]
        gen_data = [
            ["Avg Generation Time", f"{np.mean(gen_times):.2f}s"],
            ["Avg Tokens/sec", f"{np.mean(tok_speeds):.2f}"],
            ["Min Tokens/sec", f"{np.min(tok_speeds):.2f}"],
            ["Max Tokens/sec", f"{np.max(tok_speeds):.2f}"],
            ["Avg Prompt Tokens", f"{np.mean([r['prompt_tokens'] for r in gen_results]):.0f}"],
            ["Avg Completion Tokens", f"{np.mean([r['completion_tokens'] for r in gen_results]):.0f}"],
        ]
        lines.append(tabulate(gen_data, headers=["Metric", "Value"], tablefmt="simple_outline"))

    # Per-query breakdown
    lines.append("\n📊 PER-QUERY BREAKDOWN")
    query_data = []
    for r in gen_results:
        query_data.append([
            r["query"][:40] + "...",
            f"{r['retrieval_time_ms']:.0f}ms",
            f"{r['generation_time_s']:.1f}s",
            f"{r['tokens_per_second']:.1f}",
            f"{r['ram_usage_mb']:.0f} MB",
        ])
    lines.append(tabulate(
        query_data,
        headers=["Query", "Retrieval", "Generation", "Tok/s", "RAM"],
        tablefmt="simple_outline",
    ))

    lines.append("\n" + "=" * 70)
    return "\n".join(lines)


def main():
    print("🏁 Starting RAG Benchmark on Raspberry Pi 5")
    print("=" * 60)

    # Check prerequisites
    if not FAISS_INDEX_FILE.exists():
        print("❌ FAISS index not found. Run build_index.py first.")
        sys.exit(1)
    if not LLAMA_MODEL_PATH.exists():
        print(f"❌ LLaMA model not found: {LLAMA_MODEL_PATH}")
        sys.exit(1)

    all_results = {
        "timestamp": datetime.now().isoformat(),
        "system_info": {
            "cpu_count": psutil.cpu_count(),
            "total_ram_mb": psutil.virtual_memory().total / (1024 * 1024),
            "platform": sys.platform,
        },
    }

    # 1. Benchmark index loading
    print("\n[1/5] Benchmarking FAISS index load...")
    index, metadata, index_bench = benchmark_index_load()
    all_results["index_benchmark"] = index_bench

    # 2. Benchmark embedding model
    print("\n[2/5] Benchmarking embedding model load...")
    embed_model, embed_bench = benchmark_embedding_model()
    all_results["embed_benchmark"] = embed_bench

    # 3. Benchmark LLaMA model load
    print("\n[3/5] Benchmarking LLaMA model load...")
    llm, llm_bench = benchmark_llm_load()
    all_results["llm_benchmark"] = llm_bench

    # 4. Benchmark retrieval
    print("\n[4/5] Benchmarking retrieval...")
    retrieval_bench = benchmark_retrieval(index, metadata, embed_model, BENCHMARK_QUERIES)
    all_results["retrieval_benchmark"] = retrieval_bench

    # 5. Benchmark full RAG generation
    print("\n[5/5] Benchmarking full RAG pipeline...")
    all_results["memory_before_generation"] = get_memory_usage_mb()
    gen_results = benchmark_generation(llm, index, metadata, embed_model, BENCHMARK_QUERIES)
    all_results["generation_results"] = gen_results
    all_results["memory_after_generation"] = get_memory_usage_mb()

    # Save results
    results_json = RESULTS_DIR / "benchmark_results.json"
    with open(results_json, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n💾 Raw results saved to {results_json}")

    # Generate and save report
    report = generate_report(all_results)
    report_file = RESULTS_DIR / "benchmark_report.txt"
    with open(report_file, "w") as f:
        f.write(report)
    print(f"📄 Report saved to {report_file}")

    # Print report
    print("\n" + report)


if __name__ == "__main__":
    main()
