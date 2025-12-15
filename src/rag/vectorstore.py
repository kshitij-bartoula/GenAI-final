"""
Vector store management with ChromaDB
"""
import os
from typing import List, Optional
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from src.rag.embeddings import TitanEmbeddings
from dotenv import load_dotenv

load_dotenv()


class VectorStoreManager:
    """Manages document vector store with ChromaDB"""
    
    def __init__(self, persist_path: Optional[str] = None):
        self.embeddings = TitanEmbeddings()
        self.persist_path = persist_path or os.getenv("VECTORSTORE_PATH", "data/vectorstore")
        self.vectorstore = None
    
    def create_vectorstore(self, documents: List[Document]) -> Chroma:
        """Create new vector store from documents"""
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings.embeddings,
            persist_directory=self.persist_path
        )
        return self.vectorstore
    
    def load_vectorstore(self) -> Optional[Chroma]:
        """Load existing vector store from disk"""
        if os.path.exists(self.persist_path):
            self.vectorstore = Chroma(
                persist_directory=self.persist_path,
                embedding_function=self.embeddings.embeddings
            )
            return self.vectorstore
        return None
    
    def save_vectorstore(self):
        """Save vector store to disk (ChromaDB auto-persists)"""
        if self.vectorstore:
            self.vectorstore.persist()
    
    def add_documents(self, documents: List[Document]):
        """Add new documents to existing vector store"""
        if self.vectorstore is None:
            self.create_vectorstore(documents)
        else:
            self.vectorstore.add_documents(documents)
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents"""
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized")
        return self.vectorstore.similarity_search(query, k=k)
    
    def as_retriever(self, search_kwargs: Optional[dict] = None):
        """Return vector store as retriever"""
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized")
        return self.vectorstore.as_retriever(
            search_kwargs=search_kwargs or {"k": 4}
        )
