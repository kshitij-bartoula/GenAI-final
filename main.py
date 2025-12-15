"""
Main entry point for RAG Document Q&A system
"""
import os
from dotenv import load_dotenv
from src.utils.document_loader import DocumentLoader
from src.utils.text_splitter import TextSplitterManager
from src.rag.vectorstore import VectorStoreManager
from src.rag.retriever import DocumentRetriever
from src.rag.chain import RAGChain

load_dotenv()


def ingest_documents(documents_path: str = "data/documents"):
    """Ingest documents and create vector store"""
    print("=" * 60)
    print("Document Ingestion Pipeline")
    print("=" * 60)
    
    # Load documents
    print("\n1. Loading documents...")
    loader = DocumentLoader()
    documents = loader.load_directory(documents_path)
    
    if not documents:
        print("No documents found!")
        return None
    
    # Split documents
    print("\n2. Splitting documents into chunks...")
    splitter = TextSplitterManager()
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")
    
    # Create vector store
    print("\n3. Creating vector store with Titan embeddings...")
    vectorstore_manager = VectorStoreManager()
    vectorstore_manager.create_vectorstore(chunks)
    vectorstore_manager.save_vectorstore()
    print("Vector store created and saved")
    
    return vectorstore_manager


def query_system(question: str, vectorstore_manager: VectorStoreManager):
    """Query the RAG system"""
    # Initialize retriever and chain
    retriever = DocumentRetriever(vectorstore_manager)
    rag_chain = RAGChain(retriever)
    
    # Get answer
    print(f"\n{'='*60}")
    print(f"Question: {question}")
    print(f"{'='*60}\n")
    
    answer = rag_chain.query(question)
    print(answer)
    
    return answer


def main():
    """Main execution flow"""
    # Check if vector store exists
    vectorstore_manager = VectorStoreManager()
    
    if vectorstore_manager.load_vectorstore() is None:
        print("Vector store not found. Starting ingestion...")
        vectorstore_manager = ingest_documents()
        if vectorstore_manager is None:
            return
    else:
        print("✓ Loaded existing vector store")
    
    # Interactive Q&A loop
    print("\n" + "=" * 60)
    print("RAG Document Q&A System Ready")
    print("=" * 60)
    print("Type 'exit' to quit\n")
    
    while True:
        question = input("\nYour question: ").strip()
        
        if question.lower() in ['exit', 'quit', 'q']:
            print("Goodbye!")
            break
        
        if not question:
            continue
        
        try:
            query_system(question, vectorstore_manager)
        except Exception as e:
            print(f"\n✗ Error: {e}")


if __name__ == "__main__":
    main()
