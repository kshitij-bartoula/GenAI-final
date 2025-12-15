"""
Titan Text Embeddings V2 wrapper for Amazon Bedrock
"""
import os
import boto3
from typing import List
from langchain_aws import BedrockEmbeddings
from dotenv import load_dotenv

load_dotenv()


class TitanEmbeddings:
    """Wrapper for Amazon Titan Text Embeddings V2"""
    
    def __init__(self):
        # AWS credentials
        session = boto3.Session(
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            aws_session_token=os.getenv("AWS_SESSION_TOKEN"),
            region_name=os.getenv("AWS_REGION", "us-east-1")
        )
        
        # Initialize Bedrock embeddings
        self.embeddings = BedrockEmbeddings(
            client=session.client("bedrock-runtime"),
            model_id=os.getenv("BEDROCK_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"),
            region_name=os.getenv("AWS_REGION", "us-east-1")
        )
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents"""
        return self.embeddings.embed_documents(texts)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        return self.embeddings.embed_query(text)
