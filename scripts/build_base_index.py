#!/usr/bin/env python3
"""
Build the base FAISS index from VU student data.
Run this once to create the index that the playground will use.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.rag_system import RAGSystem


def main():
    print("Building base FAISS index from VU student data...")
    
    BASE_DATA_PATH = "./data/base"
    BASE_INDEX_PATH = "./indices/base_index"
    
    # Check if data exists
    if not Path(BASE_DATA_PATH).exists():
        print(f"ERROR: Data path {BASE_DATA_PATH} does not exist")
        print("Please ensure VU student data is in data/base/")
        return 1
    
    # Create RAG system with default embedding model
    rag = RAGSystem(
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        top_k=3,
        retriever_strategy="mmr"
    )
    
    # Load knowledge base
    print(f"Loading documents from {BASE_DATA_PATH}...")
    doc_count = rag.load_knowledge_base(BASE_DATA_PATH)
    
    if doc_count == 0:
        print("ERROR: No documents loaded")
        return 1
    
    print(f"Loaded {doc_count} documents")
    
    # Save index
    print(f"Saving index to {BASE_INDEX_PATH}...")
    rag.save_index(BASE_INDEX_PATH)
    
    # Test retrieval
    print("\nTesting retrieval...")
    query = "What is registration?"
    context, docs = rag.get_context(query, max_length=800)
    print(f"Query: {query}")
    print(f"Retrieved {len(docs)} documents")
    print(f"Context length: {len(context)} characters")
    
    if docs:
        print(f"\nFirst document preview:")
        print(docs[0]["content"][:200] + "...")
    
    print(f"\n✅ Base index built successfully at {BASE_INDEX_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
