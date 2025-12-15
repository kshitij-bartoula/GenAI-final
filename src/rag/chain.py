"""
RAG Chain implementation using LCEL
"""
import os
import boto3
from langchain_aws import ChatBedrock
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from src.rag.retriever import DocumentRetriever
from src.prompts.pdo_templates import PDOPromptManager
from dotenv import load_dotenv

load_dotenv()


class RAGChain:
    """RAG chain using Amazon Bedrock Nova Lite with LCEL"""
    
    def __init__(self, retriever: DocumentRetriever):
        self.retriever = retriever.get_retriever(search_type="similarity", k=4)
        self.llm = self._initialize_llm()
        self.prompt_manager = PDOPromptManager()
        self.chain = self._create_chain()
    
    def _initialize_llm(self):
        """Initialize Amazon Bedrock Nova Lite"""
        session = boto3.Session(
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            aws_session_token=os.getenv("AWS_SESSION_TOKEN"),
            region_name=os.getenv("AWS_REGION", "us-east-1")
        )
        
        client = session.client("bedrock-runtime", region_name=os.getenv("AWS_REGION"))
        
        return ChatBedrock(
            model_id=os.getenv("BEDROCK_LLM_MODEL", "us.amazon.nova-lite-v1:0"),
            client=client,
            region_name=os.getenv("AWS_REGION", "us-east-1"),
            model_kwargs={
                "temperature": 0.3,
                "max_tokens": 2048,
            },
            beta_use_converse_api=True
        )
    
    def _create_chain(self):
        """Create LCEL RAG chain with PDO prompts"""
        prompt = self.prompt_manager.get_rag_prompt()
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        # LCEL chain: retrieve -> format -> prompt -> llm -> parse
        chain = (
            {
                "context": self.retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        return chain
    
    def query(self, question: str) -> str:
        """Query the RAG system"""
        return self.chain.invoke(question)
    
    def stream_query(self, question: str):
        """Stream response from RAG system"""
        for chunk in self.chain.stream(question):
            yield chunk
