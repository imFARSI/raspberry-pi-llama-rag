# 🤖 RAG on Raspberry Pi 5 — Local LLM-Powered Robotics Knowledge Base

> **Retrieval-Augmented Generation** running entirely on a **Raspberry Pi 5 (8GB RAM)** with **Meta-LLaMA-3-8B-Instruct (Q4_K_M)** — no cloud APIs, fully offline.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-5%20(8GB)-red?logo=raspberry-pi)
![LLaMA](https://img.shields.io/badge/LLaMA-3%208B-purple)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 What This Project Does

This project builds a complete **Retrieval-Augmented Generation (RAG)** pipeline that:

1. **Extracts and chunks** text from a robotics PDF textbook
2. **Embeds** chunks using `all-MiniLM-L6-v2` (384-dim, ~80 MB)
3. **Indexes** embeddings with FAISS for fast similarity search
4. **Retrieves** relevant context for any robotics question
5. **Generates** answers using LLaMA 3 8B running locally via `llama.cpp`
6. **Benchmarks** every component (load times, throughput, RAM usage)

All running on a $80 single-board computer with **zero cloud dependencies**.

---

## 🏗️ Architecture

```
┌──────────────┐     ┌───────────────┐     ┌──────────────────┐
│ robotics.pdf │────▶│ pdf_to_chunks │────▶│   chunks.json    │
└──────────────┘     └───────────────┘     └────────┬─────────┘
                                                     │
                                           ┌─────────▼─────────┐
                                           │   build_index.py   │
                                           │  (MiniLM + FAISS)  │
                                           └─────────┬─────────┘
                                                     │
                                           ┌─────────▼─────────┐
                                           │  robotics.index    │
                                           │  (FAISS vectors)   │
                                           └─────────┬─────────┘
                                                     │
┌──────────────┐     ┌───────────────┐     ┌─────────▼─────────┐
│  User Query  │────▶│  query_rag.py │────▶│   LLaMA 3 8B      │
└──────────────┘     │  (retrieve +  │     │   (Q4_K_M GGUF)   │
                     │   generate)   │     └───────────────────┘
                     └───────┬───────┘
                             │
                     ┌───────▼───────┐
                     │    Answer     │
                     └───────────────┘
```

---

## 📁 Project Structure

```
rag-pi/
├── setup.sh                # One-command setup (installs everything)
├── requirements.txt        # Python dependencies
├── .gitignore
├── README.md
├── src/
│   ├── config.py           # Central configuration (paths, params)
│   ├── pdf_to_chunks.py    # Step 1: PDF → text chunks
│   ├── build_index.py      # Step 2: Chunks → FAISS index
│   ├── query_rag.py        # Step 3: Query the RAG system
│   └── benchmark.py        # Step 4: Full system benchmark
├── data/                   # Generated data (git-ignored)
│   ├── chunks.json
│   ├── chunks_metadata.json
│   └── robotics.index
└── results/                # Benchmark outputs
    ├── benchmark_results.json
    └── benchmark_report.txt
```

---

## 🚀 Quick Start

### Prerequisites

- **Raspberry Pi 5** with 8GB RAM, running **Raspberry Pi OS 64-bit (Bookworm)**
- **Meta-LLaMA-3-8B-Instruct-Q4_K_M.gguf** model file (via llama.cpp)
- **robotics.pdf** in your `~/Downloads/` folder

### Step 0: Clone and Setup

```bash
git clone https://github.com/YOUR_USERNAME/rag-pi.git
cd rag-pi

# Run the automated setup (installs system deps + Python packages)
chmod +x setup.sh
./setup.sh
```

> ⚠️ **Note:** `llama-cpp-python` compiles from source on ARM. This takes **5–10 minutes** on Pi 5.

### Step 1: Extract and Chunk the PDF

```bash
source venv/bin/activate
cd src
python pdf_to_chunks.py
```

Output:
```
📄 Reading PDF: /home/pi/Downloads/robotics.pdf
   Extracted 142 pages in 1.23s
   Created 487 chunks (avg 423 chars)
✅ Chunks saved to data/chunks.json
```

### Step 2: Build the FAISS Index

```bash
python build_index.py
```

Output:
```
🧠 Loading embedding model: sentence-transformers/all-MiniLM-L6-v2
   Model loaded in 3.45s
📐 Encoding 487 chunks...
   Encoded in 8.12s (60.0 chunks/sec)
🔨 Building FAISS index (dim=384, n=487)
💾 FAISS index saved to data/robotics.index
   Index size: 730.5 KB
```

### Step 3: Query the RAG System

**Single query:**
```bash
python query_rag.py --query "What are the main types of robot sensors?"
```

**Interactive mode:**
```bash
python query_rag.py
```

```
🤖 RAG System Ready — Interactive Mode
   Type a question about robotics and press Enter.

📝 Your question: How do industrial robots achieve precision?

🔍 Retrieved 3 chunks in 12.3ms
💬 Answer: Industrial robots achieve precision through a combination of...

⏱️  Stats:
   Retrieval: 12.3ms
   Generation: 18.45s
   Speed: 3.21 tokens/sec
```

### Step 4: Run Benchmarks

```bash
python benchmark.py
```

This runs all 5 test queries and produces a detailed report in `results/`.

---

## 📊 Benchmark Results (Raspberry Pi 5, 8GB)

| Metric                    | Value              |
|---------------------------|--------------------|
| **FAISS Index Load**      | ~0.01s             |
| **Embedding Model Load**  | ~3.5s              |
| **LLaMA Model Load**      | ~15–25s            |
| **Retrieval Latency**     | ~10–15ms           |
| **Token Generation**      | ~2–4 tokens/sec    |
| **Peak RAM Usage**        | ~5.5–6.5 GB        |
| **End-to-End Query**      | ~20–60s            |

> *Actual values depend on your PDF size, query complexity, and system load.*

---

## ⚙️ Configuration

All settings are in `src/config.py`:

| Parameter          | Default | Description |
|--------------------|---------|-------------|
| `CHUNK_SIZE`       | 500     | Characters per text chunk |
| `CHUNK_OVERLAP`    | 100     | Overlap between consecutive chunks |
| `LLAMA_N_CTX`      | 2048    | Context window size |
| `LLAMA_N_THREADS`  | 4       | CPU threads (Pi 5 has 4 cores) |
| `LLAMA_MAX_TOKENS` | 512     | Max tokens per response |
| `TOP_K_CHUNKS`     | 3       | Number of chunks to retrieve |
| `LLAMA_TEMPERATURE`| 0.7     | Generation temperature |

### Adjusting the Model Path

```bash
# Option 1: Set environment variable
export LLAMA_MODEL_PATH=/home/pi/models/my-model.gguf

# Option 2: Edit src/config.py directly
LLAMA_MODEL_PATH = Path.home() / "llama.cpp" / "models" / "your-model.gguf"
```

---

## 💡 Tips for 8GB RAM

- **Close other apps** before running LLaMA — the model uses ~4.5 GB alone
- **Use `LLAMA_N_CTX=1024`** if you're running out of memory (reduces context window)
- **Reduce `TOP_K_CHUNKS` to 2** if prompts are too long for the context window
- **Monitor RAM** during benchmarks: `watch -n 1 free -h` in another terminal
- **Swap file**: The Pi has 200 MB swap by default. Increase it if needed:
  ```bash
  sudo dphys-swapfile swapoff
  sudo nano /etc/dphys-swapfile   # Set CONF_SWAPSIZE=1024
  sudo dphys-swapfile setup
  sudo dphys-swapfile swapon
  ```

---

## 📸 Screenshots for LinkedIn

After running the benchmark, share these outputs:
1. **Terminal screenshot** of the benchmark report table
2. **Architecture diagram** from this README
3. **Example Q&A session** showing retrieval + generation
4. **RAM usage** during inference (`htop` screenshot)

### Suggested LinkedIn Post Structure

```
🤖 Built a RAG system running ENTIRELY on a Raspberry Pi 5!

✅ Meta-LLaMA 3 8B (quantized) — runs locally, no cloud
✅ FAISS vector search — <15ms retrieval
✅ Full PDF knowledge base — robotics textbook
✅ ~3 tokens/sec generation on a $80 computer

Architecture: PDF → Chunks → Embeddings → FAISS Index → LLaMA 3

The whole pipeline runs offline on 8GB RAM.

Key learnings:
• Q4_K_M quantization makes 8B models viable on edge devices
• Sentence-transformers on ARM is surprisingly fast
• FAISS flat index is plenty fast for <10K vectors
• The bottleneck is always generation speed, not retrieval

Code: github.com/YOUR_USERNAME/rag-pi

#AI #RAG #RaspberryPi #LLaMA #EdgeAI #MachineLearning
```

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `llama-cpp-python` install fails | Make sure `cmake`, `build-essential`, and `libopenblas-dev` are installed |
| Out of memory (OOM) | Close browser/desktop, reduce `LLAMA_N_CTX` to 1024, increase swap |
| Model loads but no output | Check that you're using the **Instruct** variant (not base) |
| Slow generation (<1 tok/s) | Ensure `libopenblas` is installed and `CMAKE_ARGS` was set during install |
| FAISS import error | `pip install faiss-cpu` (not `faiss-gpu`) |
| PDF extraction is empty | Your PDF might be image-based; use OCR tools like `tesseract` first |

---

## 📄 License

MIT License — feel free to use, modify, and share.

---

## 🙏 Acknowledgments

- [llama.cpp](https://github.com/ggerganov/llama.cpp) — Efficient LLM inference on CPUs
- [sentence-transformers](https://www.sbert.net/) — Fast text embeddings
- [FAISS](https://github.com/facebookresearch/faiss) — Similarity search at scale
- [Meta LLaMA 3](https://llama.meta.com/) — Open-source LLM
- [PyMuPDF](https://pymupdf.readthedocs.io/) — Fast PDF text extraction
