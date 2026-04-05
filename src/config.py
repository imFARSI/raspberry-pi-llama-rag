"""
Central configuration for the RAG system on Raspberry Pi 5 (8GB RAM).
Adjust paths and parameters here — all other scripts import from this file.
"""
import os
from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# Source PDF — change this if your PDF is elsewhere
PDF_PATH = Path.home() / "Downloads" / "robotics.pdf"

# Processed outputs
CHUNKS_FILE = DATA_DIR / "chunks.json"
FAISS_INDEX_FILE = DATA_DIR / "robotics.index"
FAISS_METADATA_FILE = DATA_DIR / "chunks_metadata.json"

# LLaMA model path — update to wherever you placed the GGUF file
# Common locations after llama.cpp install:
LLAMA_MODEL_PATH = Path.home() / "llama.cpp" / "models" / "Meta-Llama-3-8B-Instruct-Q4_K_M.gguf"

# If you stored it elsewhere, set the environment variable:
#   export LLAMA_MODEL_PATH=/path/to/your/model.gguf
if os.environ.get("LLAMA_MODEL_PATH"):
    LLAMA_MODEL_PATH = Path(os.environ["LLAMA_MODEL_PATH"])

# ──────────────────────────────────────────────
# Chunking parameters
# ──────────────────────────────────────────────
CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 100       # overlapping characters between consecutive chunks
MIN_CHUNK_LENGTH = 50     # discard chunks shorter than this

# ──────────────────────────────────────────────
# Embedding model
# ──────────────────────────────────────────────
# all-MiniLM-L6-v2: ~80 MB, 384-dim, extremely fast on ARM
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# ──────────────────────────────────────────────
# LLaMA inference parameters (tuned for 8 GB Pi 5)
# ──────────────────────────────────────────────
LLAMA_N_CTX = 2048        # context window (keep small to save RAM)
LLAMA_N_BATCH = 64        # batch size for prompt processing
LLAMA_N_THREADS = 4       # Pi 5 has 4 Cortex-A76 cores
LLAMA_N_GPU_LAYERS = 0    # no GPU on Pi
LLAMA_MAX_TOKENS = 512    # max tokens to generate per response
LLAMA_TEMPERATURE = 0.7
LLAMA_TOP_P = 0.9
LLAMA_REPEAT_PENALTY = 1.1

# ──────────────────────────────────────────────
# Retrieval parameters
# ──────────────────────────────────────────────
TOP_K_CHUNKS = 3          # number of chunks to retrieve per query

# ──────────────────────────────────────────────
# Prompt template (LLaMA 3 Instruct format)
# ──────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions about robotics. "
    "Use ONLY the provided context to answer. If the context does not contain "
    "enough information, say so honestly. Be concise and accurate."
)

RAG_PROMPT_TEMPLATE = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

Context from the robotics knowledge base:
---
{context}
---

Question: {question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
