#!/bin/bash
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# RAG System Setup Script for Raspberry Pi 5 (8GB RAM)
# Raspberry Pi OS (64-bit Bookworm) assumed
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
set -e

echo "╔══════════════════════════════════════════════════════════╗"
echo "║   RAG System Setup — Raspberry Pi 5 (8GB)              ║"
echo "╚══════════════════════════════════════════════════════════╝"

# ── 1. System dependencies ──────────────────────────────────────
echo ""
echo "📦 [1/5] Installing system dependencies..."
sudo apt update
sudo apt install -y \
    python3-venv \
    python3-pip \
    python3-dev \
    build-essential \
    cmake \
    libopenblas-dev \
    liblapack-dev \
    gfortran \
    pkg-config

# ── 2. Create virtual environment ───────────────────────────────
echo ""
echo "🐍 [2/5] Creating Python virtual environment..."
VENV_DIR="$(dirname "$0")/venv"
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    echo "   Created venv at $VENV_DIR"
else
    echo "   Venv already exists at $VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
pip install --upgrade pip setuptools wheel

# ── 3. Install Python packages ──────────────────────────────────
echo ""
echo "📚 [3/5] Installing Python packages (this may take a while on Pi)..."

# Install numpy first (needed by faiss)
pip install numpy>=1.26.0

# Install sentence-transformers (includes torch for ARM)
pip install sentence-transformers==3.4.1

# Install FAISS CPU
pip install faiss-cpu==1.9.0.post1

# Install llama-cpp-python (will compile from source for ARM)
echo ""
echo "   ⚙️  Installing llama-cpp-python (compiling for ARM — ~5-10 min)..."
CMAKE_ARGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS" \
    pip install llama-cpp-python==0.3.8

# Install remaining dependencies
pip install pymupdf==1.25.4 psutil>=6.1.0 tabulate>=0.9.0 tqdm>=4.66.0

# ── 4. Verify installations ─────────────────────────────────────
echo ""
echo "✅ [4/5] Verifying installations..."
python3 -c "
import sys
print(f'Python: {sys.version}')

import numpy; print(f'numpy: {numpy.__version__}')
import torch; print(f'torch: {torch.__version__}')
import sentence_transformers; print(f'sentence-transformers: {sentence_transformers.__version__}')
import faiss; print(f'faiss-cpu: OK ({faiss.get_num_threads()} threads)')
import llama_cpp; print(f'llama-cpp-python: {llama_cpp.__version__}')
import fitz; print(f'pymupdf: {fitz.__doc__}')
import psutil; print(f'psutil: {psutil.__version__}')
print()
print('All packages installed successfully! ✅')
"

# ── 5. Check for prerequisites ──────────────────────────────────
echo ""
echo "🔍 [5/5] Checking prerequisites..."
PDF_PATH="$HOME/Downloads/robotics.pdf"
if [ -f "$PDF_PATH" ]; then
    echo "   ✅ PDF found: $PDF_PATH"
else
    echo "   ⚠️  PDF not found: $PDF_PATH"
    echo "      Make sure robotics.pdf is in ~/Downloads/"
fi

# Check for LLaMA model in common locations
MODEL_FOUND=false
for MODEL_PATH in \
    "$HOME/llama.cpp/models/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf" \
    "$HOME/models/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf" \
    "$HOME/llama.cpp/models/meta-llama-3-8b-instruct.Q4_K_M.gguf"; do
    if [ -f "$MODEL_PATH" ]; then
        echo "   ✅ LLaMA model found: $MODEL_PATH"
        MODEL_FOUND=true
        break
    fi
done
if [ "$MODEL_FOUND" = false ]; then
    echo "   ⚠️  LLaMA model not found in common locations."
    echo "      Update LLAMA_MODEL_PATH in src/config.py or set the env var:"
    echo "      export LLAMA_MODEL_PATH=/path/to/your/model.gguf"
fi

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║   Setup complete! 🎉                                   ║"
echo "║                                                        ║"
echo "║   Activate the venv:                                   ║"
echo "║     source venv/bin/activate                           ║"
echo "║                                                        ║"
echo "║   Then run:                                            ║"
echo "║     cd src                                             ║"
echo "║     python pdf_to_chunks.py    # Step 1: chunk PDF     ║"
echo "║     python build_index.py      # Step 2: build index   ║"
echo "║     python query_rag.py        # Step 3: query RAG     ║"
echo "║     python benchmark.py        # Step 4: benchmark     ║"
echo "╚══════════════════════════════════════════════════════════╝"
