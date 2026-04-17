# 🤖 Pi-Local RAG — Ultra-Fast LLM Robotics Knowledge Base

> **Retrieval-Augmented Generation** running entirely offline on a **Raspberry Pi 5 (8GB RAM)**. Featuring a beautiful localhost Web UI, NDJSON text streaming, and the blazing fast **Llama-3.2-3B-Instruct** model.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20UI-black?logo=flask)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-5%20(8GB)-red?logo=raspberry-pi)
![LLaMA](https://img.shields.io/badge/LLaMA-3.2%203B-purple)

https://github.com/user-attachments/assets/a738fa76-2880-474a-b299-f7e94855c1b4


![License](https://img.shields.io/badge/License-MIT-green)

---

## 🎥 Real-Time Demo
*(Watch the Raspberry Pi 5 seamlessly process RAG streams entirely on-device!)*

<video src="https://raw.githubusercontent.com/imFARSI/raspberry-pi-llama-rag/master/demo_video.mp4" width="100%" controls="controls" muted="muted"></video>

---

## 📋 What This Project Does

This codebase is a heavily optimized **Retrieval-Augmented Generation (RAG)** pipeline custom-tailored to bypass the strict physical hardware constraints of ARM architectures (like the Raspberry Pi 5).

1. **Extracts & Chunks** text from a massive robotics PDF textbook.
2. **Embeds** chunks using `all-MiniLM-L6-v2` (384-dim, ~80 MB).
3. **Indexes** embeddings with FAISS for fast similarity search.
4. **Retrieves** relevant context for any robotics question.
5. **Streams Generation** using Llama-3.2-3B-Instruct running strictly on CPU.
6. **Dynamic Web UI** featuring a ChatGPT-style real-time typing interface, complete with an AbortController "Stop Response" button and interactive RAG / Just-LLaMA toggles.

All running on an $80 single-board computer with **zero cloud dependencies**.

---

## 🏗️ Architecture

```text
┌──────────────┐     ┌───────────────┐     ┌──────────────────┐
│ robotics.pdf │────▶│ pdf_to_chunks │────▶│   chunks.json    │
└──────────────┘     └───────────────┘     └────────┬─────────┘
                                                     │
                                           ┌─────────▼─────────┐
                                           │   build_index.py  │
                                           └─────────┬─────────┘
                                                     │
                                           ┌─────────▼─────────┐
                                           │  robotics.index   │
                                           └─────────┬─────────┘
                                                     │
┌──────────────┐     ┌───────────────┐     ┌─────────▼─────────┐
│              │────▶│    app.py     │────▶│  Llama-3.2-3B     │
│   Flask UI   │     │  (REST API +  │     │  (Q4_K_M GGUF)    │
│              │◀────│ NDJSON Stream)│◀────│                   │
└──────────────┘     └───────────────┘     └───────────────────┘
```

---

## ⚡ Technical Achievements (A Note on Pi 5 Optimization)

Running `llama.cpp` alongside PyTorch (required for `sentence-transformers`) is incredibly difficult on ARM Linux. PyTorch forcefully injects its own OpenBLAS threading library which directly collides with LLaMA's OpenMP math library, causing terrifying CPU starvation (dropping generation speeds from 5 tokens/s down to 0.2 tokens/second).

This repository completely circumvents this issue by:
1. **Lazy Loading:** Stripping PyTorch from the global startup script and selectively calling it only when a specific RAG query is triggered, maintaining absolute peak speed for raw LLaMA conversations.
2. **OMP Thread Override:** Enforcing strict OpenMP and OpenBLAS thread fencing natively inside the Flask wrapper (`OMP_NUM_THREADS="4"`).
3. **Single-Threaded REST APIs:** Running Flask with `threaded=False` to prevent Python's GIL from bottlenecking C++ inference.
4. **Optimized Prefill Threading:** Explicitly applying `n_threads_batch=4` directly during Llama-3 initialization to ensure that prompt-ingestion parallelizes correctly on the Pi 5's Cortex cores.

---

## 🚀 Quick Start

### Prerequisites
- **Raspberry Pi 5** with 8GB RAM, running **Raspberry Pi OS 64-bit**
- **Llama-3.2-3B-Instruct-Q4_K_M.gguf** model file from HuggingFace
- Python 3.11+

### 1. Clone exactly from imFARSI
```bash
git clone https://github.com/imFARSI/raspi-local-rag.git
cd raspi-local-rag
```

### 2. Environment Setup
*(Make sure to run `./setup.sh` to compile `llama-cpp-python` with standard CMAKE bindings).*
```bash
chmod +x setup.sh
./setup.sh
```

### 3. Build Your Knowledge Base
Ensure your `robotics.pdf` file is safely within your home directory, and then index it:
```bash
source venv/bin/activate
python src/pdf_to_chunks.py
python src/build_index.py
```

### 4. Launch the Localhost Copilot
```bash
python src/app.py
```
*Wait 5-10 seconds. Your Chromium Web Browser will automatically pop open to `http://127.0.0.1:5000` with the custom Chat interface!*

---

## 📁 Project Structure

```text
raspi-local-rag/
├── src/
│   ├── app.py              # Main Flask Web Server + SSE Broadcaster
│   ├── config.py           # Central configuration
│   ├── query_rag.py        # Core RAG Generator Pipeline 
│   ├── pdf_to_chunks.py    # Extracts text
│   └── build_index.py      # Embeds FAISS index
├── templates/
│   └── index.html          # Beautiful Front-End CSS/JS UI
├── data/                   # (Auto-generated Data)
├── setup.sh                # Install scripts
├── requirements.txt
└── README.md
```

---

## 📄 License
MIT License
