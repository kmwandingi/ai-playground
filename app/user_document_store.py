from pathlib import Path
from typing import List, Optional
import tempfile

import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
import pandas as pd


class UserDocumentStore:
    """ChromaDB-based store for user-uploaded documents."""

    def __init__(
        self,
        persist_directory: str = "./indices/user_chroma",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        collection_name: str = "user_documents",
    ):
        self.persist_directory = persist_directory
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        try:
            self.collection = self.client.get_collection(name=collection_name)
        except Exception:
            self.collection = self.client.create_collection(name=collection_name)

    def add_documents(self, documents: List[Document]) -> int:
        """Add documents to ChromaDB."""
        if not documents:
            return 0

        ids = [f"doc_{i}_{hash(doc.page_content)}" for i, doc in enumerate(documents)]
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        embeddings = self.embeddings.embed_documents(texts)
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        
        return len(documents)

    def add_file(self, file_path: Path, file_type: str) -> int:
        """Add a file to the store. Returns number of documents added."""
        documents = self._load_file(file_path, file_type)
        return self.add_documents(documents)

    def add_uploaded_file(self, uploaded_file, file_type: str) -> int:
        """Add a Streamlit uploaded file to the store."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_type}") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = Path(tmp.name)
        
        try:
            count = self.add_file(tmp_path, file_type)
            return count
        finally:
            tmp_path.unlink(missing_ok=True)

    def query(self, query_text: str, top_k: int = 3) -> List[Document]:
        """Query the store for relevant documents."""
        if self.collection.count() == 0:
            return []

        query_embedding = self.embeddings.embed_query(query_text)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
        )
        
        documents = []
        if results and results["documents"] and results["documents"][0]:
            for i, text in enumerate(results["documents"][0]):
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                documents.append(Document(page_content=text, metadata=metadata))
        
        return documents

    def get_document_count(self) -> int:
        """Get total number of documents in the store."""
        return self.collection.count()

    def clear(self) -> None:
        """Clear all documents from the store."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.create_collection(name=self.collection_name)

    def _load_file(self, file_path: Path, file_type: str) -> List[Document]:
        """Load documents from a file."""
        documents = []
        
        if file_type == "txt":
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                chunks = self._chunk_text(content)
                for i, chunk in enumerate(chunks):
                    documents.append(Document(
                        page_content=chunk,
                        metadata={"source": file_path.name, "chunk": i}
                    ))
        
        elif file_type == "csv":
            df = pd.read_csv(file_path)
            for idx, row in df.iterrows():
                content = "\n".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val))
                if content.strip():
                    documents.append(Document(
                        page_content=content,
                        metadata={"source": file_path.name, "row": idx}
                    ))
        
        elif file_type == "parquet":
            df = pd.read_parquet(file_path)
            for idx, row in df.iterrows():
                content = "\n".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val))
                if content.strip():
                    documents.append(Document(
                        page_content=content,
                        metadata={"source": file_path.name, "row": idx}
                    ))
        
        return documents

    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """Simple text chunking."""
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = start + chunk_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            start = end - overlap
        
        return chunks
