"""
Streamlit UI for RAG Document Q&A System
Provides file upload, document management, and interactive chatbot interface
"""

import streamlit as st
import os
import sys
from pathlib import Path
import tempfile
import shutil
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils.document_loader import DocumentLoader
from src.utils.text_splitter import TextSplitterManager
from src.rag.embeddings import TitanEmbeddings
from src.rag.vectorstore import VectorStoreManager
from src.rag.retriever import DocumentRetriever
from src.rag.chain import RAGChain
from src.prompts.pdo_templates import PDOPromptManager

# Configure page
st.set_page_config(
    page_title="Leapfrog Technology Q&A",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define helper function before session state initialization
def get_documents_from_directory_init():
    """Get list of documents for initial session state"""
    docs_dir = Path("data/documents")
    if not docs_dir.exists():
        return []
    supported_extensions = [".pdf", ".docx", ".txt", ".md"]
    files = []
    for ext in supported_extensions:
        files.extend(docs_dir.glob(f"*{ext}"))
    return [f.name for f in files if f.is_file()]

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore_ready" not in st.session_state:
    st.session_state.vectorstore_ready = False
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []
if "directory_files" not in st.session_state:
    st.session_state.directory_files = get_documents_from_directory_init()


def initialize_components():
    """Initialize RAG components (cached)"""
    if "rag_chain" not in st.session_state:
        with st.spinner("Initializing RAG system..."):
            # Initialize vector store manager (it creates its own embeddings)
            vectorstore_manager = VectorStoreManager()
            
            # Check if vectorstore exists
            vectorstore_path = Path("data/vectorstore")
            if vectorstore_path.exists() and any(vectorstore_path.iterdir()):
                vectorstore = vectorstore_manager.load_vectorstore()
                st.session_state.vectorstore_ready = True
            else:
                vectorstore = None
                st.session_state.vectorstore_ready = False
            
            # Initialize retriever and chain
            if vectorstore:
                retriever_manager = DocumentRetriever(vectorstore_manager)
                rag_chain = RAGChain(retriever_manager)
                
                st.session_state.rag_chain = rag_chain
                st.session_state.vectorstore_manager = vectorstore_manager
            else:
                st.session_state.vectorstore_manager = vectorstore_manager


def get_documents_from_directory():
    """Get list of documents already in data/documents/ directory"""
    docs_dir = Path("data/documents")
    if not docs_dir.exists():
        return []
    
    supported_extensions = [".pdf", ".docx", ".txt", ".md"]
    files = []
    for ext in supported_extensions:
        files.extend(docs_dir.glob(f"*{ext}"))
    
    return [f.name for f in files if f.is_file()]


def ingest_directory_documents():
    """Process and ingest documents from data/documents/ directory"""
    try:
        docs_dir = Path("data/documents")
        if not docs_dir.exists():
            return False, "data/documents/ directory not found"
        
        # Load documents from directory
        loader = DocumentLoader()
        documents = loader.load_directory(str(docs_dir))
        
        if not documents:
            return False, "No documents found in data/documents/"
        
        # Split documents
        splitter = TextSplitterManager()
        chunks = splitter.split_documents(documents)
        
        # Create or update vectorstore
        vectorstore_manager = st.session_state.vectorstore_manager
        
        if st.session_state.vectorstore_ready:
            # Add to existing vectorstore
            vectorstore_manager.add_documents(chunks)
        else:
            # Create new vectorstore
            vectorstore_manager.create_vectorstore(chunks)
            st.session_state.vectorstore_ready = True
        
        # Save vectorstore
        vectorstore_manager.save_vectorstore()
        
        # Reinitialize RAG chain with updated vectorstore
        retriever_manager = DocumentRetriever(vectorstore_manager)
        rag_chain = RAGChain(retriever_manager)
        st.session_state.rag_chain = rag_chain
        
        # Update directory files list
        st.session_state.directory_files = get_documents_from_directory()
        
        return True, f"Successfully ingested {len(documents)} documents from directory into {len(chunks)} chunks"
        
    except Exception as e:
        return False, f"Error during directory ingestion: {str(e)}"


def get_documents_from_directory():
    """Get list of documents already in data/documents/ directory"""
    docs_dir = Path("data/documents")
    if not docs_dir.exists():
        return []
    
    supported_extensions = [".pdf", ".docx", ".txt", ".md"]
    files = []
    for ext in supported_extensions:
        files.extend(docs_dir.glob(f"*{ext}"))
    
    return [f.name for f in files if f.is_file()]


def ingest_directory_documents():
    """Process and ingest documents from data/documents/ directory"""
    try:
        docs_dir = Path("data/documents")
        if not docs_dir.exists():
            return False, "data/documents/ directory not found"
        
        # Load documents from directory
        loader = DocumentLoader()
        documents = loader.load_directory(str(docs_dir))
        
        if not documents:
            return False, "No documents found in data/documents/"
        
        # Split documents
        splitter = TextSplitterManager()
        chunks = splitter.split_documents(documents)
        
        # Create or update vectorstore
        vectorstore_manager = st.session_state.vectorstore_manager
        
        if st.session_state.vectorstore_ready:
            # Add to existing vectorstore
            vectorstore_manager.add_documents(chunks)
        else:
            # Create new vectorstore
            vectorstore_manager.create_vectorstore(chunks)
            st.session_state.vectorstore_ready = True
        
        # Save vectorstore
        vectorstore_manager.save_vectorstore()
        
        # Reinitialize RAG chain with updated vectorstore
        retriever_manager = DocumentRetriever(vectorstore_manager)
        rag_chain = RAGChain(retriever_manager)
        st.session_state.rag_chain = rag_chain
        
        # Update directory files list
        st.session_state.directory_files = get_documents_from_directory()
        
        return True, f"Successfully ingested {len(documents)} documents from directory into {len(chunks)} chunks"
        
    except Exception as e:
        return False, f"Error during directory ingestion: {str(e)}"


def ingest_uploaded_files(uploaded_files):
    """Process and ingest uploaded files into vectorstore"""
    if not uploaded_files:
        return False, "No files uploaded"
    
    try:
        # Create temp directory for uploaded files
        temp_dir = Path(tempfile.mkdtemp())
        saved_files = []
        
        # Save uploaded files to temp directory
        for uploaded_file in uploaded_files:
            file_path = temp_dir / uploaded_file.name
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            saved_files.append(str(file_path))
        
        # Load documents
        loader = DocumentLoader()
        documents = []
        for file_path in saved_files:
            try:
                docs = loader.load_document(file_path)
                documents.extend(docs)
            except Exception as e:
                st.warning(f"Failed to load {Path(file_path).name}: {str(e)}")
        
        if not documents:
            return False, "No documents could be loaded"
        
        # Split documents
        splitter = TextSplitterManager()
        chunks = splitter.split_documents(documents)
        
        # Create or update vectorstore
        vectorstore_manager = st.session_state.vectorstore_manager
        
        if st.session_state.vectorstore_ready:
            # Add to existing vectorstore
            vectorstore_manager.add_documents(chunks)
        else:
            # Create new vectorstore
            vectorstore_manager.create_vectorstore(chunks)
            st.session_state.vectorstore_ready = True
        
        # Save vectorstore
        vectorstore_manager.save_vectorstore()
        
        # Reinitialize RAG chain with updated vectorstore
        retriever_manager = DocumentRetriever(vectorstore_manager)
        rag_chain = RAGChain(retriever_manager)
        st.session_state.rag_chain = rag_chain
        
        # Clean up temp directory
        shutil.rmtree(temp_dir)
        
        # Update uploaded files list
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.uploaded_files:
                st.session_state.uploaded_files.append(uploaded_file.name)
        
        return True, f"Successfully ingested {len(documents)} documents into {len(chunks)} chunks"
        
    except Exception as e:
        return False, f"Error during ingestion: {str(e)}"


def main():
    """Main Streamlit application"""
    
    # Initialize components
    initialize_components()
    
    # Sidebar
    with st.sidebar:
        st.title("📚 Document Management")
        
        # File upload section
        st.subheader("Upload Documents")
        uploaded_files = st.file_uploader(
            "Choose files (PDF, DOCX, TXT, MD)",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            help="Upload documents to add to the knowledge base"
        )
        
        if st.button("Process Files", type="primary", disabled=not uploaded_files):
            with st.spinner("Processing documents..."):
                success, message = ingest_uploaded_files(uploaded_files)
                if success:
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)
        
        # Documents from data/documents/ directory
        st.divider()
        st.subheader("📂 Documents in data/documents/")
        directory_files = get_documents_from_directory()
        
        if directory_files:
            st.info(f"Found {len(directory_files)} file(s) in directory")
            with st.expander("View files", expanded=False):
                for idx, filename in enumerate(directory_files, 1):
                    st.text(f"{idx}. {filename}")
            
            if st.button("Ingest Directory Files", type="secondary"):
                with st.spinner("Processing directory documents..."):
                    success, message = ingest_directory_documents()
                    if success:
                        st.success(message)
                        st.rerun()
                    else:
                        st.error(message)
        else:
            st.caption("No files found. Drop files into data/documents/ folder.")
        
        # Show uploaded files (via UI)
        st.divider()
        if st.session_state.uploaded_files:
            st.subheader("📤 UI Uploaded Documents")
            for idx, filename in enumerate(st.session_state.uploaded_files, 1):
                st.text(f"{idx}. {filename}")
        
        # System status
        st.divider()
        st.subheader("System Status")
        if st.session_state.vectorstore_ready:
            st.success("✅ Vector store ready")
            total_docs = len(st.session_state.uploaded_files) + len(st.session_state.directory_files)
            st.info(f"📄 Documents available: {total_docs}")
            if st.session_state.uploaded_files:
                st.caption(f"• UI uploads: {len(st.session_state.uploaded_files)}")
            if st.session_state.directory_files:
                st.caption(f"• Directory files: {len(st.session_state.directory_files)}")
        else:
            st.warning("⚠️ No documents indexed yet")
            st.info("Upload via UI or place in data/documents/")
        
        # Clear chat button
        st.divider()
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    
    # Main content area
    st.title("🚀 Leapfrog Technology Q&A")
    st.markdown("""
    Welcome to Leapfrog Technology Inc.'s AI-powered Q&A assistant! Ask me anything about:
    
    **📋 Available Categories:**
    - 🎯 **Employee Onboarding & Welcome Process**
    - 🔒 **Security & Compliance Policies** (ISO 27001, GDPR, Nepal Data Protection)
    - 🏢 **Organization Structure & Leadership** (520 employees, 8 departments)
    - 💼 **Active Projects & Technology** (23 ongoing projects across FinTech, E-commerce, Healthcare)
    - 💰 **Employee Benefits & Compensation** (Health insurance, PF, bonuses, allowances)
    - 📅 **Leave & Attendance Policies** (Annual, sick, casual, maternity, paternity leave)
    - ⚖️ **Code of Conduct & Ethics** (Professional conduct, confidentiality)
    - 💻 **Technical Development Standards** (Coding practices, Git workflow, testing)
    - 📞 **Employee Directory & Contacts** (Leadership team, department heads)
    - 📝 **HR Policies & Procedures** (Recruitment, performance reviews, grievances)
    
    ---
    """)
    
    # Check if system is ready
    if not st.session_state.vectorstore_ready:
        st.info("👈 Please add documents using the sidebar to get started!")
        st.markdown("""
        ### How to use:
        
        **Method 1: UI Upload** (Quick & Easy)
        1. Use sidebar file uploader → Choose files
        2. Click "Process Files" to index
        
        **Method 2: Directory Drop** (Bulk Upload)
        1. Place files in `data/documents/` folder
        2. Click "Ingest Directory Files" in sidebar
        
        **Then:**
        3. Ask questions in the chat below
        4. Get AI-generated answers with citations
        """)
        return
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.rag_chain.query(prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    error_msg = f"Error generating response: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})


if __name__ == "__main__":
    main()
