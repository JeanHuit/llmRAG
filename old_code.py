import os
import logging
from typing import List, Dict, Tuple
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from gpt4all import GPT4All

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RAGSystem:
    def __init__(self, config_path: str = ".env"):
        """Initialize the RAG system with configuration from environment variables."""
        load_dotenv(config_path)
        
        # Configuration
        self.pdf_folder = os.getenv("PDF_FOLDER", "pdfs")
        self.collection_name = os.getenv("CHROMA_COLLECTION", "pdf_chunks")
        self.model_path = os.getenv("MODEL_PATH")
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
        self.embedding_model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        
        # Initialize components
        self.embedding_model = None
        self.llm_model = None
        self.client = None
        self.collection = None
        
        self._validate_config()
    
    def _validate_config(self):
        """Validate the configuration and check required files/directories."""
        if not os.path.isdir(self.pdf_folder):
            raise FileNotFoundError(f"PDF folder '{self.pdf_folder}' does not exist.")
        
        if not self.model_path or not os.path.exists(self.model_path):
            raise FileNotFoundError(f"LLM model path '{self.model_path}' does not exist.")
    
    def initialize_models(self):
        """Initialize the embedding model and LLM."""
        logger.info("Initializing embedding model...")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        
        logger.info("Initializing LLM model...")
        self.llm_model = GPT4All(self.model_path)
        
        logger.info("Initializing ChromaDB...")
        self.client = chromadb.Client(Settings(anonymized_telemetry=False))
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        if not text.strip():
            return []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            
            # Try to break at sentence boundaries if possible
            if end < len(text):
                # Look for sentence endings within the last 200 characters
                last_period = text.rfind('.', start, end)
                last_exclamation = text.rfind('!', start, end)
                last_question = text.rfind('?', start, end)
                
                sentence_end = max(last_period, last_exclamation, last_question)
                if sentence_end > start + self.chunk_size * 0.7:  # Only if it's not too short
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start += self.chunk_size - self.chunk_overlap
        
        return chunks
    
    def extract_pdf_text(self, pdf_path: str) -> str:
        """Extract text from a PDF file."""
        try:
            reader = PdfReader(pdf_path)
            text = ""
            
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    # Clean up the text
                    page_text = page_text.replace('\n\n', '\n').strip()
                    text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
            
            return text.strip()
        
        except Exception as e:
            logger.error(f"Error extracting text from {pdf_path}: {e}")
            return ""
    
    def process_pdfs(self) -> List[Dict]:
        """Process all PDFs in the specified folder."""
        docs = []
        pdf_files = [f for f in os.listdir(self.pdf_folder) if f.lower().endswith('.pdf')]
        
        if not pdf_files:
            logger.warning(f"No PDF files found in '{self.pdf_folder}'")
            return docs
        
        logger.info(f"Processing {len(pdf_files)} PDF files...")
        
        for filename in pdf_files:
            pdf_path = os.path.join(self.pdf_folder, filename)
            logger.info(f"Processing: {filename}")
            
            text = self.extract_pdf_text(pdf_path)
            if text:
                chunks = self.chunk_text(text)
                docs.append({
                    "filename": filename,
                    "text": text,
                    "chunks": chunks,
                    "chunk_count": len(chunks)
                })
                logger.info(f"  Created {len(chunks)} chunks from {filename}")
            else:
                logger.warning(f"  No text extracted from {filename}")
        
        return docs
    
    def create_embeddings(self, docs: List[Dict], reset_collection: bool = True):
        """Create embeddings and store them in ChromaDB."""
        if not self.embedding_model:
            raise RuntimeError("Embedding model not initialized. Call initialize_models() first.")
        
        # Create or get collection
        try:
            if reset_collection:
                try:
                    self.client.delete_collection(name=self.collection_name)
                except:
                    pass  # Collection might not exist
                self.collection = self.client.create_collection(name=self.collection_name)
            else:
                self.collection = self.client.get_or_create_collection(name=self.collection_name)
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            raise
        
        total_chunks = sum(doc["chunk_count"] for doc in docs)
        logger.info(f"Creating embeddings for {total_chunks} chunks...")
        
        processed_chunks = 0
        
        for doc in docs:
            filename = doc["filename"]
            chunks = doc["chunks"]
            
            # Process chunks in batches for better performance
            batch_size = 10
            for i in range(0, len(chunks), batch_size):
                batch_chunks = chunks[i:i + batch_size]
                batch_embeddings = self.embedding_model.encode(batch_chunks)
                
                # Prepare data for ChromaDB
                documents = []
                embeddings = []
                ids = []
                metadatas = []
                
                for j, chunk in enumerate(batch_chunks):
                    chunk_idx = i + j
                    if chunk.strip():  # Only process non-empty chunks
                        documents.append(chunk)
                        embeddings.append(batch_embeddings[j].tolist())
                        ids.append(f"{filename}_{chunk_idx}")
                        metadatas.append({
                            "filename": filename,
                            "chunk_idx": chunk_idx,
                            "chunk_length": len(chunk)
                        })
                
                # Store in ChromaDB
                if documents:
                    try:
                        self.collection.add(
                            documents=documents,
                            embeddings=embeddings,
                            ids=ids,
                            metadatas=metadatas
                        )
                        processed_chunks += len(documents)
                        
                        if processed_chunks % 50 == 0:
                            logger.info(f"  Processed {processed_chunks}/{total_chunks} chunks")
                    
                    except Exception as e:
                        logger.error(f"Error storing batch: {e}")
                        continue
        
        logger.info(f"Successfully stored {processed_chunks} chunks in ChromaDB")
    
    def query_rag(self, question: str, top_k: int = 5, max_context_length: int = 3000) -> Dict:
        """Query the RAG system with a question."""
        if not self.collection:
            try:
                self.collection = self.client.get_collection(name=self.collection_name)
            except Exception as e:
                raise RuntimeError(f"Collection '{self.collection_name}' not found. Run extract_and_store() first.")
        
        if not self.llm_model:
            raise RuntimeError("LLM model not initialized. Call initialize_models() first.")
        
        # Retrieve relevant chunks
        try:
            results = self.collection.query(
                query_texts=[question],
                n_results=top_k
            )
        except Exception as e:
            logger.error(f"Error querying ChromaDB: {e}")
            return {"error": str(e)}
        
        if not results['documents'][0]:
            return {
                "answer": "No relevant documents found.",
                "sources": [],
                "context_length": 0
            }
        
        # Combine context, respecting max length
        context_parts = []
        context_length = 0
        sources = []
        
        for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
            if context_length + len(doc) > max_context_length:
                break
            
            context_parts.append(f"[Source {i+1}: {metadata['filename']}]\n{doc}")
            context_length += len(doc)
            sources.append({
                "filename": metadata['filename'],
                "chunk_idx": metadata['chunk_idx']
            })
        
        context = "\n\n".join(context_parts)
        
        # Generate response
        prompt = f"""Based on the following context, answer the question. If the context doesn't contain enough information to answer the question, say so clearly.

Context:
{context}

Question: {question}

Answer:"""
        
        try:
            response = self.llm_model.generate(prompt, max_tokens=512, temp=0.7)
            return {
                "answer": response.strip(),
                "sources": sources,
                "context_length": context_length,
                "context": context if len(context) < 1000 else context[:1000] + "..."
            }
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {"error": f"Error generating response: {e}"}
    
    def extract_and_store(self, reset_collection: bool = True):
        """Complete pipeline: extract PDFs, create embeddings, and store."""
        self.initialize_models()
        docs = self.process_pdfs()
        
        if docs:
            self.create_embeddings(docs, reset_collection)
            return True
        else:
            logger.warning("No documents processed")
            return False
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection."""
        if not self.collection:
            try:
                self.collection = self.client.get_collection(name=self.collection_name)
            except:
                return {"error": "Collection not found"}
        
        try:
            count = self.collection.count()
            return {
                "total_chunks": count,
                "collection_name": self.collection_name
            }
        except Exception as e:
            return {"error": str(e)}


def main():
    """Example usage of the RAG system."""
    rag = RAGSystem()
    
    # Extract and store documents
    print("Extracting and storing documents...")
    if rag.extract_and_store():
        print("Documents processed successfully!")
        
        # Show collection stats
        stats = rag.get_collection_stats()
        print(f"Collection stats: {stats}")
        
        # Example queries
        questions = [
            "What is the main topic of the documents?",
            "Can you summarize the key points?",
            "What are the most important findings mentioned?"
        ]
        
        for question in questions:
            print(f"\nQuestion: {question}")
            result = rag.query_rag(question)
            
            if "error" in result:
                print(f"Error: {result['error']}")
            else:
                print(f"Answer: {result['answer']}")
                print(f"Sources: {len(result['sources'])} documents")
                print(f"Context length: {result['context_length']} characters")
    else:
        print("Failed to process documents")


if __name__ == "__main__":
    main()