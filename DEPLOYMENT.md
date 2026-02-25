# AI Playground - Deployment Guide

Quick setup guide for deploying AI Playground on a new instance.

## Prerequisites

- Python 3.11 or 3.12 (3.14+ not yet supported by ChromaDB)
- [Astral `uv`](https://docs.astral.sh/uv/) package manager
- Ollama for local LLM inference (or compatible endpoint)

## Quick Start (Local)

```bash
# 1. Clone repository
git clone <repo-url>
cd ai-playground

# 2. Install uv (if not installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. Pin Python version (important!)
uv python install 3.11
uv python pin 3.11

# 4. Create environment and install dependencies
uv sync

# 5. Copy environment config
cp .env.example .env

# 6. Install and start Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 7. Download models
ollama pull mistral:7b
ollama pull llama3.1:8b

# 8. Build base knowledge index (one-time)
uv run python scripts/build_base_index.py

# 9. Run the app
uv run streamlit run playground.py
```

Access at: `http://localhost:8501`

## Cluster Deployment (HPC/GPU)

For clusters without sudo access:

```bash
# 1. Clone repository
git clone <repo-url>
cd ai-playground

# 2. Install uv to user directory (if HTTP2 fails, use --http1.1)
curl -LsSf --http1.1 https://astral.sh/uv/install.sh | sh

# 3. Pin Python 3.11 (critical for ChromaDB compatibility)
uv python install 3.11
uv python pin 3.11

# 4. Install dependencies
uv sync

# 5. Install Ollama to user directory
mkdir -p ~/.local/bin
curl -L https://ollama.com/download/ollama-linux-amd64 -o ~/.local/bin/ollama
chmod +x ~/.local/bin/ollama

# 6. Start Ollama server
nohup ollama serve > ~/ollama.log 2>&1 &

# 7. Download models
ollama pull mistral:7b

# 8. Build base index
uv run python scripts/build_base_index.py

# 9. Run app (headless for server)
uv run streamlit run playground.py --server.headless true
```

**Access via SSH tunnel** (from local machine):
```bash
ssh -L 8501:localhost:8501 <cluster-host>
# Then open http://localhost:8501 in browser
```

## GPU Instances

For A30/A100 GPUs, use larger models:

```bash
ollama pull llama3.1:13b    # 13B model
ollama pull llama3.1:70b    # 70B (requires 48GB+ VRAM)
```

Update `.env`:
```bash
DEFAULT_MODEL=llama3.1:70b
```

## Configuration

Edit `.env` for custom settings:

- `OLLAMA_BASE_URL`: Ollama API endpoint (default: `http://localhost:11434`)
- `DEFAULT_MODEL`: Default LLM model (default: `mistral:7b`)
- `DEFAULT_EMBEDDING_MODEL`: Embedding model for RAG
- `DEFAULT_TOP_K`: Number of documents to retrieve (default: 3)
- `DEFAULT_TEMPERATURE`: LLM temperature (default: 0.2)

## Data Setup

Place your knowledge base files in `data/base/`:
- Supported formats: CSV, Parquet
- Expected columns: `question`, `answer`, `url` (or similar)

Rebuild index after adding data:
```bash
uv run python scripts/build_base_index.py
```

## Troubleshooting

**Python 3.14 compatibility error:**
```bash
rm -rf .venv
uv python install 3.11
uv python pin 3.11
uv sync
```

**HTTP2 error during uv install:**
```bash
curl -LsSf --http1.1 https://astral.sh/uv/install.sh | sh
```

**Ollama not found:**
```bash
which ollama
ollama list
```

**Out of memory:**
- Use smaller models (7B instead of 70B)
- Reduce `DEFAULT_TOP_K` in `.env`

## Production Options

```bash
# Custom port
uv run streamlit run playground.py --server.port 8080

# Headless mode (server)
uv run streamlit run playground.py --server.headless true
```

## Support

See `README.md` for architecture details and `PLAN.md` for development notes.
