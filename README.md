# AI Playground

A minimal RAG experimentation tool for VU users to test different AI configurations side-by-side.

## Purpose

- **A/B Testing**: Compare two different RAG configurations simultaneously
- **User Uploads**: Add your own documents and see how they affect AI responses
- **Configuration Exploration**: Experiment with embedding models, retriever strategies, temperature, etc.
- **Educational**: Understand how different settings impact AI behavior

## Features

- Side-by-side comparison (Config A vs Config B)
- Shared prompt across both configurations
- Upload custom documents (PDF, TXT, CSV, Parquet)
- ChromaDB integration for user documents
- Base VU knowledge + user knowledge separation
- Real-time RAG configuration changes

## Quick Start

See **[DEPLOYMENT.md](DEPLOYMENT.md)** for full setup instructions.

**TL;DR:**
```bash
# Clone and setup
git clone <repo-url>
cd ai-playground

# Pin Python 3.11 (important!)
uv python install 3.11
uv python pin 3.11

# Install dependencies
uv sync

# Download models
ollama pull mistral:7b

# Build base index
uv run python scripts/build_base_index.py

# Run app
uv run streamlit run playground.py
```

**Cluster deployment:** See [DEPLOYMENT.md](DEPLOYMENT.md#cluster-deployment-hpcgpu)

## Setup

```bash
cd ai-playground
uv python install 3.11
uv venv .venv
source .venv/bin/activate
uv sync
```

Build the base FAISS index from VU student data (one-time setup):
```bash
uv run python scripts/build_base_index.py
```

Ensure Ollama is running:
```bash
ollama serve &
ollama pull mistral:7b
```

## Running

```bash
uv run streamlit run playground.py
```

Open `http://localhost:8501` in your browser.

## Architecture

- **Streamlit UI**: Single-file playground interface
- **RAG System**: LangChain + FAISS (base) + ChromaDB (user uploads)
- **LLM Provider**: Ollama (local)
- **Document Processing**: Automatic chunking and embedding

## Configuration Options

### RAG Backend
- LangChain RAGSystem (default)

### Experiment Settings
- **Embedding Model**: all-MiniLM-L6-v2, BAAI/bge-small-en-v1.5, etc.
- **Retriever Strategy**: similarity, mmr, similarity_score_threshold
- **Top K Documents**: 1-10
- **Rerank Strategy**: none, cross-encoder
- **LLM Temperature**: 0.0-1.0
- **Generation Model**: mistral:7b, llama3.1:8b, etc.

## Use Cases

1. **Test prompt sensitivity**: Same prompt, different models
2. **Compare retrieval strategies**: MMR vs similarity search
3. **Evaluate embeddings**: Compare different embedding models
4. **Document impact**: See how adding specific docs changes responses
5. **Temperature effects**: Compare creative vs factual responses
