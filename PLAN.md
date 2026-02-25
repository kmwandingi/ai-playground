# AI Playground - Plan

## Plan

- [x] Create project structure
- [x] Set up minimal dependencies (uv + pyproject.toml)
- [x] Copy essential RAG components from StudentServiceBot
- [x] Implement ChromaDB for user-uploaded documents
- [x] Build Streamlit UI with A/B comparison
- [x] Add file upload functionality
- [x] Test with sample configurations

## File Index (What Each File Does)

### Core Components
- `app/rag_system.py` — Minimal RAG logic with LangChain + FAISS for base knowledge
- `app/user_document_store.py` — ChromaDB integration for user-uploaded documents
- `app/ollama_client.py` — Ollama LLM provider client (OpenAI-compatible API)
- `app/config.py` — Pydantic settings for configuration
- `playground.py` — Main Streamlit UI with side-by-side A/B comparison
- `style.css` — Custom CSS for modern, professional UI styling
- `scripts/build_base_index.py` — One-time setup script to build base FAISS index
- `pyproject.toml` — uv dependencies (streamlit, langchain, chromadb, faiss, sentence-transformers)
- `.env` — Environment configuration (Ollama URL, default models, RAG settings)

### Data & Indices
- `data/base/` — Base knowledge documents (VU FAQs, CSV/Parquet files)
- `data/user_uploads/` — User-uploaded documents (TXT, CSV, Parquet)
- `indices/base_index/` — FAISS index for base knowledge (auto-created on first run)
- `indices/user_chroma/` — ChromaDB persistent store for user uploads

### Documentation
- `README.md` — Setup instructions, architecture overview, use cases
- `PLAN.md` — This file - plan, file index, changelog
- `.gitignore` — Excludes indices, user uploads, .env, Python cache

## Changelog

### 2026-02-25: Project initialization and implementation
- Created ai-playground folder structure in `/Users/k.n.m.mwandingivu.nl/Documents/Projects/ai-playground`
- Copied minimal components from StudentServiceBot: Ollama client, config pattern
- Implemented simplified RAGSystem with FAISS (no conversation memory, focused on retrieval)
- Built UserDocumentStore with ChromaDB for persistent user document storage
- Created Streamlit playground UI with:
  - Side-by-side Config A vs Config B comparison
  - Shared settings panel (embedding model, retriever strategy, top-k, rerank, temperature, model)
  - File upload functionality (TXT, CSV, Parquet)
  - Real-time document count display
  - Detailed metrics (latency, context length, retrieved docs)
- Installed all dependencies via `uv sync` (142 packages)
- Successfully launched playground at http://localhost:8503
- Architecture: Minimal, clean, focused on A/B testing for RAG configurations
- Key difference from StudentServiceBot: Separate base knowledge (FAISS) + user uploads (ChromaDB)

### 2026-02-25: Critical fixes - Default VU data and metrics
- Copied VU student FAQ data to `data/base/` (6 files: web FAQs, ServiceNow, StudentDesk, docs chunks, prospective Q&A)
- Total: 4,609 VU documents loaded as base knowledge
- Fixed RAG initialization: Added `@st.cache_resource` to `get_base_rag_system()` for proper caching
- Fixed index persistence: Each embedding model gets its own index path to avoid conflicts
- Fixed metrics display: Simplified `get_rag_response()` to take config dict directly
- Added `initialize_base_knowledge()` to ensure base index builds on app startup
- Added error handling in `get_rag_response()` to catch silent failures
- Added initialization status display in UI
- Base knowledge now loads automatically on first query and persists across sessions
- Verified in CLI: RAG retrieves 2 docs with 542 chars for "What is registration?" query

### 2026-02-25: System prompt fix - VU-specific responses
- **Root cause**: Responses were generic because no system prompt was used
- **Solution**: Copied `DEFAULT_SYSTEM_PROMPT` exactly from StudentServiceBot
- System prompt instructs LLM to:
  - Act as VU student service assistant
  - Respond only using university data provided in context
  - Thank students, use clear language, admit when unsure
  - Only share URLs explicitly present in context
  - Think step-by-step considering context
- Modified `get_rag_response()` to use system message in chat format
- Now responses will be structured and VU-specific like StudentServiceBot, not generic

### 2026-02-25: Architecture fix - Pre-built base index
- **Issue**: Base index was being built on-the-fly in Streamlit, causing complexity and bugs
- **Solution**: Separated concerns properly
  - Created `scripts/build_base_index.py` - one-time setup script to build base FAISS index
  - Simplified Streamlit to only load pre-built index, not build it
  - User uploads (ChromaDB) remain the only dynamic component
- Base index: 4,609 VU documents, pre-built at `./indices/base_index`
- Streamlit now just loads the index and serves queries
- Cleaner separation: setup (build index) vs runtime (serve queries)

### 2026-02-25: UI redesign - Modern, professional layout
- **Goal**: Create a clean, modern UI that's easy to use and visually professional
- **Changes implemented**:
  - Removed sidebar completely - all controls in main area
  - Ultra-compact layout fitting everything in 100vh (one viewport)
  - File upload always visible on far right, aligned with header
  - Single-row config panels (A and B) with labels and tooltips
  - Custom CSS in `style.css` with VU branding
- **Final design**:
  - Header: Title + tagline inline, file upload right-aligned (3.5rem height)
  - Config rows: Label | Model | Retriever | Temperature | Top-K (all with help tooltips)
  - VU Blue (#00A6D6) for primary actions and focus states
  - Compact spacing: 0.5rem padding, 0.25rem margins
  - Clean typography: 2rem header, 1rem tagline
- **UX improvements**:
  - All config options visible at once with explanatory tooltips
  - Conditional buttons (Add/Clear) appear only when needed
  - VU blue focus border on inputs (replacing default red)
  - Professional appearance suitable for hackathon demo
  - Minimal vertical space usage - prompt and responses visible without scrolling
