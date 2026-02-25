from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


class RAGSystem:
    """Minimal RAG system with FAISS for base knowledge."""

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        top_k: int = 3,
        retriever_strategy: str = "mmr",
    ) -> None:
        self.embedding_model = embedding_model
        self.top_k = top_k
        self.retriever_strategy = retriever_strategy
        
        self.embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)
        self.vector_store: Optional[FAISS] = None
        self.retriever = None

    def load_index(self, path: str) -> bool:
        """Load persisted FAISS index."""
        index_path = Path(path)
        if not index_path.exists():
            return False

        try:
            self.vector_store = FAISS.load_local(
                str(index_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            self._refresh_retriever()
            return True
        except Exception:
            return False

    def save_index(self, path: str) -> None:
        """Persist FAISS index to disk."""
        if not self.vector_store:
            raise ValueError("No vector store to save.")
        
        index_path = Path(path)
        index_path.mkdir(parents=True, exist_ok=True)
        self.vector_store.save_local(str(index_path))

    def load_knowledge_base(self, source_path: str) -> int:
        """Build vector store from CSV/Parquet files."""
        documents = self._load_documents(Path(source_path))
        if not documents:
            return 0

        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        self._refresh_retriever()
        return len(documents)

    def add_documents(self, documents: List[Document]) -> None:
        """Add new documents to existing vector store."""
        if not documents:
            return
            
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
        else:
            self.vector_store.add_documents(documents)
        
        self._refresh_retriever()

    def retrieve_documents(self, query: str, top_k: Optional[int] = None) -> List[Document]:
        """Retrieve relevant documents for a query."""
        if not self.retriever:
            return []

        k = top_k or self.top_k
        if k != self.top_k:
            search_kwargs = {"k": k}
            temp_retriever = self.vector_store.as_retriever(
                search_type=self.retriever_strategy,
                search_kwargs=search_kwargs,
            )
            return temp_retriever.invoke(query)
        
        return self.retriever.invoke(query)

    def get_context(self, query: str, max_length: int = 1000) -> Tuple[str, List[Dict[str, Any]]]:
        """Get context string and metadata for a query."""
        documents = self.retrieve_documents(query)
        
        context_parts = []
        used_docs = []
        total_length = 0

        for doc in documents:
            text = doc.page_content.strip()
            if not text:
                continue

            if total_length + len(text) > max_length:
                break

            context_parts.append(text)
            used_docs.append({
                "content": text,
                "metadata": dict(doc.metadata or {}),
            })
            total_length += len(text)

        return "\n\n".join(context_parts), used_docs

    def _refresh_retriever(self) -> None:
        """Refresh the retriever with current settings."""
        if not self.vector_store:
            self.retriever = None
            return

        search_kwargs = {"k": self.top_k}
        self.retriever = self.vector_store.as_retriever(
            search_type=self.retriever_strategy,
            search_kwargs=search_kwargs,
        )

    def _load_documents(self, path: Path) -> List[Document]:
        """Load documents from path (file or directory)."""
        if path.is_dir():
            documents = []
            for file_path in sorted(path.glob("*.parquet")):
                documents.extend(self._load_from_file(file_path))
            for file_path in sorted(path.glob("*.csv")):
                documents.extend(self._load_from_file(file_path))
            return documents

        if path.is_file():
            return self._load_from_file(path)

        return []

    def _load_from_file(self, file_path: Path) -> List[Document]:
        """Load documents from a single CSV or Parquet file."""
        ext = file_path.suffix.lower()
        
        try:
            if ext == ".parquet":
                df = pd.read_parquet(file_path)
            elif ext == ".csv":
                df = pd.read_csv(file_path)
            else:
                return []
        except Exception:
            return []

        documents = []
        for _, record in df.iterrows():
            doc = self._record_to_document(record.to_dict(), file_path)
            if doc:
                documents.append(doc)
        
        return documents

    def _record_to_document(self, record: Dict[str, Any], source: Path) -> Optional[Document]:
        """Convert a record to a LangChain Document."""
        if not record:
            return None

        lowered = {key.lower(): key for key in record.keys()}
        
        def pick(*candidates: str) -> str:
            for candidate in candidates:
                actual = lowered.get(candidate.lower())
                if actual and record.get(actual):
                    value = record[actual]
                    if pd.notna(value):
                        return str(value).strip()
            return ""

        metadata = {"source": str(source)}
        
        has_qa = "question" in lowered and "answer" in lowered
        has_web = all(k in lowered for k in ["question_text", "answer_text"])
        
        if has_web:
            question = pick("question_text")
            answer = pick("answer_text")
            url = pick("source_url", "url")
            if url:
                metadata["url"] = url
            content = f"Q: {question}\nA: {answer}"
        elif has_qa:
            question = pick("question")
            answer = pick("answer")
            content = f"Q: {question}\nA: {answer}"
        else:
            content = "\n".join(f"{k}: {v}" for k, v in record.items() if pd.notna(v) and str(v).strip())

        if not content.strip():
            return None

        return Document(page_content=content, metadata=metadata)
