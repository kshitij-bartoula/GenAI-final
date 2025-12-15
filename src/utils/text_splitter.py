"""
Text splitting strategies for optimal chunking
"""
import os
from typing import List
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()


class TextSplitterManager:
    """Manages text splitting with configurable strategies"""
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        separators: List[str] = None
    ):
        self.chunk_size = chunk_size or int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap = chunk_overlap or int(os.getenv("CHUNK_OVERLAP", "200"))
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len
        )
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        return self.splitter.split_documents(documents)
    
    def split_text(self, text: str) -> List[str]:
        """Split raw text into chunks"""
        return self.splitter.split_text(text)
    
    @staticmethod
    def create_semantic_splitter(chunk_size: int = 1000):
        """Create semantic-aware splitter for code/structured data"""
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=100,
            separators=["\n\n", "\n", "```", "###", "##", "#", " ", ""]
        )
