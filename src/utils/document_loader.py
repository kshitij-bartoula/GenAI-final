"""
Document loading utilities for multiple formats
"""
import os
from typing import List
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader
)


class DocumentLoader:
    """Loads documents from various file formats"""
    
    SUPPORTED_EXTENSIONS = {
        '.pdf': PyPDFLoader,
        '.txt': TextLoader,
        '.docx': Docx2txtLoader,
        '.md': UnstructuredMarkdownLoader
    }
    
    @classmethod
    def load_document(cls, file_path: str) -> List[Document]:
        """Load a single document"""
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = path.suffix.lower()
        
        if extension not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {extension}")
        
        loader_class = cls.SUPPORTED_EXTENSIONS[extension]
        loader = loader_class(str(path))
        
        return loader.load()
    
    @classmethod
    def load_directory(cls, directory_path: str) -> List[Document]:
        """Load all supported documents from a directory"""
        path = Path(directory_path)
        
        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory_path}")
        
        all_documents = []
        
        for file_path in path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in cls.SUPPORTED_EXTENSIONS:
                try:
                    documents = cls.load_document(str(file_path))
                    all_documents.extend(documents)
                    print(f"✓ Loaded: {file_path.name}")
                except Exception as e:
                    print(f"✗ Failed to load {file_path.name}: {e}")
        
        print(f"\nTotal documents loaded: {len(all_documents)}")
        return all_documents
