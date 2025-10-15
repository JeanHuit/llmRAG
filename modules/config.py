import os
from dotenv import load_dotenv


class Config:
    """Configuration management for the RAG system."""
    
    def __init__(self, config_path: str = ".env"):
        """Initialize configuration from environment variables and .env file."""
        load_dotenv(config_path)
        
        # Configuration
        self.pdf_folder = os.getenv("PDF_FOLDER", "pdfs")
        self.collection_name = os.getenv("CHROMA_COLLECTION", "pdf_chunks")
        self.model_path = os.getenv("MODEL_PATH")
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
        self.embedding_model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self.sessions_folder = os.getenv("SESSIONS_FOLDER", "sessions")
        self.chroma_db_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")