# AI Playground - Deployment Guide

Quick setup guide for deploying AI Playground on a new instance.

## Prerequisites

- Python 3.11+
- [Astral `uv`](https://docs.astral.sh/uv/) package manager
- Ollama for local LLM inference

## Quick Start

```bash
# 1. Clone repository
git clone <repo-url>
cd ai-playground

# 2. Install uv (if not installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. Create environment and install dependencies
uv sync

# 4. Copy environment config
cp .env.example .env

# 5. Install and start Ollama
# macOS/Linux:
curl -fsSL https://ollama.com/install.sh | sh

# 6. Download models
ollama pull mistral:7b
ollama pull llama3.1:8b

# 7. Build base knowledge index (one-time setup)
uv run python scripts/build_base_index.py

# 8. Run the app
uv run streamlit run playground.py
```

Access at: `http://localhost:8501`

## Larger Models (GPU Instances)

For faster GPUs (A30, A100), use larger models:

```bash
# 13B models
ollama pull llama3.1:13b
ollama pull mixtral:8x7b

# 70B models (requires 48GB+ VRAM)
ollama pull llama3.1:70b
ollama pull mixtral:8x22b
```

Update `.env` to use larger models:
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

**Ollama not found:**
```bash
# Check Ollama is running
ollama list

# Start Ollama service (if needed)
ollama serve
```

**Model download slow:**
```bash
# Download in background
nohup ollama pull mistral:7b &
```

**Out of memory:**
- Use smaller models (7B instead of 70B)
- Reduce `DEFAULT_TOP_K` in `.env`
- Clear user uploads in UI

## Production Deployment

For production use:

```bash
# Run with custom port
uv run streamlit run playground.py --server.port 8080

# Run headless (no browser)
uv run streamlit run playground.py --server.headless true

# Enable CORS for external access
uv run streamlit run playground.py --server.enableCORS true
```

## GPU Optimization

For NVIDIA GPUs, ensure Ollama uses GPU:

```bash
# Check GPU detection
nvidia-smi

# Ollama automatically uses GPU if available
# Monitor GPU usage:
watch -n 1 nvidia-smi
```

## Support

See `README.md` for architecture details and `PLAN.md` for development notes.
