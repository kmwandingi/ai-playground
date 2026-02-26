import time
from pathlib import Path
from typing import Dict, Any, Optional

import streamlit as st
from langchain_core.documents import Document

from app.config import settings
from app.ollama_client import OllamaClient
from app.rag_system import RAGSystem
from app.user_document_store import UserDocumentStore


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI student service assistant. "
    "Your main job is to assist incoming or current students at Vrije Universiteit Amsterdam with their questions. "
    "You respond only using the university's data that is provided to you. "
    "Always thank the student for their question. "
    "Use clear and kind language when responding and respond with 'I don't know' when you are not sure. "
    "Only share valid URLs that are explicitly present in the context. DO NOT invent or guess URLs. "
    "Think step by step considering the entire context and chat history, while responding to the student's current question."
)


st.set_page_config(page_title="AI Playground", layout="wide")

# Load custom CSS
def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

BASE_INDEX_PATH = "./indices/base_index"


@st.cache_resource
def get_ollama_client():
    return OllamaClient(settings.ollama_base_url)


@st.cache_resource
def get_user_store(embedding_model: str):
    return UserDocumentStore(
        persist_directory="./indices/user_chroma",
        embedding_model=embedding_model,
    )


@st.cache_resource
def get_base_rag_system(embedding_model: str, top_k: int, retriever_strategy: str) -> RAGSystem:
    """Load pre-built base RAG system."""
    rag = RAGSystem(
        embedding_model=embedding_model,
        top_k=top_k,
        retriever_strategy=retriever_strategy,
    )
    
    # Load pre-built index (must exist - run scripts/build_base_index.py first)
    loaded = rag.load_index(BASE_INDEX_PATH)
    if not loaded:
        raise RuntimeError(
            f"Base index not found at {BASE_INDEX_PATH}. "
            "Run 'uv run python scripts/build_base_index.py' to build it."
        )
    
    return rag


def get_rag_response(
    config: Dict[str, Any],
    user_store: UserDocumentStore,
    query: str,
) -> Dict[str, Any]:
    """Get RAG-enhanced response."""
    total_start = time.time()
    
    rag_system = get_base_rag_system(
        config["embedding_model"],
        config["top_k"],
        config["retriever_strategy"]
    )
    
    base_context, base_docs = rag_system.get_context(query, max_length=800)
    
    user_context = ""
    user_docs = []
    if config["use_user_docs"] and user_store.get_document_count() > 0:
        user_retrieved = user_store.query(query, top_k=config["top_k"])
        user_docs = [{"content": doc.page_content, "metadata": doc.metadata} for doc in user_retrieved]
        user_context = "\n\n".join(doc.page_content for doc in user_retrieved)
    
    retrieval_time = time.time() - total_start
    combined_context = f"{base_context}\n\n{user_context}".strip()
    
    ollama = get_ollama_client()
    
    messages = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    
    if combined_context:
        user_message = f"Context:\n{combined_context}\n\nQuestion: {query}"
    else:
        user_message = query
    
    messages.append({"role": "user", "content": user_message})
    
    llm_start = time.time()
    response = ollama.chat(
        model=config["model"],
        messages=messages,
        params={"temperature": config["temperature"]}
    )
    llm_latency = time.time() - llm_start
    total_latency = time.time() - total_start
    
    output_text = response["choices"][0]["message"]["content"]
    
    return {
        "output": output_text,
        "base_docs": base_docs,
        "user_docs": user_docs,
        "llm_latency": llm_latency,
        "retrieval_latency": retrieval_time,
        "total_latency": total_latency,
        "context_length": len(combined_context),
    }


def render_single_row_config(panel_id: str, default_config: Dict[str, Any], label: str) -> Dict[str, Any]:
    """Render ultra-compact single-row configuration with labels and tooltips."""
    
    ollama = get_ollama_client()
    available_models = ollama.list_models()
    if not available_models:
        available_models = ["mistral:7b", "llama3.1:8b"]
    
    retriever_map = {"similarity": "similarity", "mmr": "mmr"}
    
    # Color coding for A/B
    color = "#3B82F6" if label == "A" else "#8B5CF6"
    
    # Single row with all controls
    cols = st.columns([0.3, 1.5, 0.8, 0.8, 0.6])
    
    with cols[0]:
        st.markdown(f"<span style='color: {color}; font-weight: 700; font-size: 1.5rem;'>{label}</span>", unsafe_allow_html=True)
    
    with cols[1]:
        model = st.selectbox(
            "Model",
            available_models,
            index=0 if not default_config.get("model") else (
                available_models.index(default_config["model"]) if default_config["model"] in available_models else 0
            ),
            key=f"{panel_id}_model",
            help="LLM model for generating responses. Mistral is balanced, Llama is more creative."
        )
    
    with cols[2]:
        retriever_display = default_config.get("retriever_strategy", "mmr")
        retriever_idx = 0 if retriever_display == "similarity" else 1
        retriever_choice = st.selectbox(
            "Retriever",
            list(retriever_map.keys()),
            index=retriever_idx,
            key=f"{panel_id}_retriever",
            help="Similarity: finds most similar docs. MMR: balances similarity with diversity to avoid redundant results."
        )
        retriever_strategy = retriever_map[retriever_choice]
    
    with cols[3]:
        temperature = st.number_input(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=default_config.get("temperature", 0.2),
            step=0.1,
            key=f"{panel_id}_temp",
            help="Controls randomness: 0.0 = focused/deterministic, 1.0 = creative/random"
        )
    
    with cols[4]:
        top_k = st.number_input(
            "Top-K",
            min_value=1,
            max_value=10,
            value=default_config.get("top_k", 3),
            key=f"{panel_id}_topk",
            help="Number of documents to retrieve from knowledge base (1-10)"
        )
    
    return {
        "embedding_model": default_config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
        "retriever_strategy": retriever_strategy,
        "top_k": top_k,
        "rerank_strategy": "none",
        "temperature": temperature,
        "model": model,
        "use_user_docs": True,
    }


def main():
    # Header: title + tagline on left, file upload always on far right
    user_store = get_user_store(settings.default_embedding_model)
    
    # 2-column layout: left for title, right for file upload
    col1, col2 = st.columns([2.5, 1.5])
    
    with col1:
        st.markdown("# 🎮 AI Playground <span style='color: #6B7280; font-size: 1rem; font-weight: 400; margin-left: 0.5rem;'>Try same prompts and see different model outputs</span>", unsafe_allow_html=True)
    
    with col2:
        # File upload area with conditional buttons
        if uploaded_file := st.file_uploader(
            "file_upload",
            type=["txt", "csv", "parquet"],
            label_visibility="collapsed"
        ):
            # Show buttons when file is uploaded - take 30% of upload area
            btn_col1, btn_col2 = st.columns([1, 1])
            with btn_col1:
                if st.button("Add", key="add_doc", use_container_width=True):
                    file_type = uploaded_file.name.split(".")[-1]
                    count = user_store.add_uploaded_file(uploaded_file, file_type)
                    st.rerun()
            with btn_col2:
                if user_store.get_document_count() > 0:
                    if st.button("Clear", key="clear_docs", use_container_width=True):
                        user_store.clear()
                        st.rerun()
    
    if "config_a" not in st.session_state:
        st.session_state.config_a = {
            "embedding_model": settings.default_embedding_model,
            "retriever_strategy": settings.default_retriever_strategy,
            "top_k": settings.default_top_k,
            "rerank_strategy": "none",
            "temperature": settings.default_temperature,
            "model": settings.default_model,
            "use_user_docs": True,
        }
    
    if "config_b" not in st.session_state:
        st.session_state.config_b = {
            "embedding_model": settings.default_embedding_model,
            "retriever_strategy": "similarity",
            "top_k": settings.default_top_k,
            "rerank_strategy": "none",
            "temperature": 0.7,
            "model": settings.default_model,
            "use_user_docs": True,
        }
    
    # Ultra-compact config in single row with A/B color coding
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="config-row-a">', unsafe_allow_html=True)
        config_a = render_single_row_config("a", st.session_state.config_a, "A")
        st.session_state.config_a = config_a
        st.markdown('</div>', unsafe_allow_html=True)
    with col_b:
        st.markdown('<div class="config-row-b">', unsafe_allow_html=True)
        config_b = render_single_row_config("b", st.session_state.config_b, "B")
        st.session_state.config_b = config_b
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Query input - compact
    query = st.text_input(
        "💬 Question:",
        placeholder="Ask a question to compare...",
        key="query_input"
    )
    
    if st.button("Compare", type="primary"):
        if not query.strip():
            st.warning("Please enter a question")
        else:
            col1, col2 = st.columns(2)
            
            with col1:
                with st.spinner("⚙️ Config A..."):
                    try:
                        result_a = get_rag_response(config_a, user_store, query)
                        
                        st.markdown('<div class="response-card-a">', unsafe_allow_html=True)
                        st.markdown("<h3 style='color: #3B82F6;'>Response A</h3>", unsafe_allow_html=True)
                        st.write(result_a["output"])
                        
                        with st.expander("📊 Details"):
                            col1a, col2a, col3a, col4a, col5a = st.columns(5)
                            with col1a:
                                st.metric("Total", f"{result_a['total_latency']:.2f}s")
                            with col2a:
                                st.metric("LLM", f"{result_a['llm_latency']:.2f}s")
                            with col3a:
                                st.metric("Context", result_a["context_length"])
                            with col4a:
                                st.metric("Base", len(result_a["base_docs"]))
                            with col5a:
                                st.metric("User", len(result_a["user_docs"]))
                            
                            if result_a["base_docs"]:
                                st.caption("Base documents:")
                                for i, doc in enumerate(result_a["base_docs"][:3]):
                                    st.text(f"{i+1}. {doc['content'][:100]}...")
                            
                            if result_a["user_docs"]:
                                st.caption("User documents:")
                                for i, doc in enumerate(result_a["user_docs"][:3]):
                                    st.text(f"{i+1}. {doc['content'][:100]}...")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    except Exception as e:
                        st.error(f"❌ Config A: {e}")
                
            with col2:
                with st.spinner("⚙️ Config B..."):
                    try:
                        result_b = get_rag_response(config_b, user_store, query)
                        
                        st.markdown('<div class="response-card-b">', unsafe_allow_html=True)
                        st.markdown("<h3 style='color: #8B5CF6;'>Response B</h3>", unsafe_allow_html=True)
                        st.write(result_b["output"])
                        
                        with st.expander("📊 Details"):
                            col1b, col2b, col3b, col4b, col5b = st.columns(5)
                            with col1b:
                                st.metric("Total", f"{result_b['total_latency']:.2f}s")
                            with col2b:
                                st.metric("LLM", f"{result_b['llm_latency']:.2f}s")
                            with col3b:
                                st.metric("Context", result_b["context_length"])
                            with col4b:
                                st.metric("Base", len(result_b["base_docs"]))
                            with col5b:
                                st.metric("User", len(result_b["user_docs"]))
                            
                            if result_b["base_docs"]:
                                st.caption("Base documents:")
                                for i, doc in enumerate(result_b["base_docs"][:3]):
                                    st.text(f"{i+1}. {doc['content'][:100]}...")
                            
                            if result_b["user_docs"]:
                                st.caption("User documents:")
                                for i, doc in enumerate(result_b["user_docs"][:3]):
                                    st.text(f"{i+1}. {doc['content'][:100]}...")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    except Exception as e:
                        st.error(f"❌ Config B: {e}")


if __name__ == "__main__":
    main()
