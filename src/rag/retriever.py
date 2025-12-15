"""
Document retriever with configurable strategies
"""
from typing import List
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from src.rag.vectorstore import VectorStoreManager


class DocumentRetriever:
    """Handles document retrieval with various strategies"""
    
    def __init__(self, vectorstore_manager: VectorStoreManager):
        self.vectorstore_manager = vectorstore_manager
    
    def get_retriever(self, search_type: str = "similarity", k: int = 4) -> BaseRetriever:
        """
        Get retriever with specified search strategy
        
        Args:
            search_type: "similarity" or "mmr" (maximal marginal relevance)
            k: Number of documents to retrieve
        """
        search_kwargs = {"k": k}
        
        if search_type == "mmr":
            search_kwargs["fetch_k"] = k * 2
            search_kwargs["lambda_mult"] = 0.5
        
        return self.vectorstore_manager.as_retriever(search_kwargs=search_kwargs)
    
    def retrieve_with_scores(self, query: str, k: int = 4) -> List[tuple]:
        """Retrieve documents with similarity scores"""
        if self.vectorstore_manager.vectorstore is None:
            raise ValueError("Vector store not initialized")
        
        return self.vectorstore_manager.vectorstore.similarity_search_with_score(query, k=k)
