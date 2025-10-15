import os
import json
import logging
from typing import List, Dict, Tuple, Optional
from datetime import datetime
from pathlib import Path

import chromadb
from chromadb.config import Settings
from gpt4all import GPT4All
from sentence_transformers import SentenceTransformer

from modules.conversation import ConversationMemory
from modules.document_processor import DocumentProcessor
from modules.config import Config

logger = logging.getLogger(__name__)


class CompletePersistentRAGSystem:
    """Complete RAG system with persistent ChromaDB storage and conversation memory."""
    
    def __init__(self, config_path: str = ".env"):
        """Initialize the complete RAG system."""
        self.config = Config(config_path)
        
        # Configuration
        self.pdf_folder = self.config.pdf_folder
        self.collection_name = self.config.collection_name
        self.model_path = self.config.model_path
        self.chunk_size = self.config.chunk_size
        self.chunk_overlap = self.config.chunk_overlap
        self.embedding_model_name = self.config.embedding_model_name
        self.sessions_folder = self.config.sessions_folder
        self.chroma_db_path = self.config.chroma_db_path
        
        # Initialize components
        self.embedding_model = None
        self.llm_model = None
        self.client = None
        self.collection = None
        self.memory = ConversationMemory()
        self.document_processor = DocumentProcessor(self.pdf_folder, self.chunk_size, self.chunk_overlap)
        
        # Create necessary folders
        os.makedirs(self.pdf_folder, exist_ok=True)
        os.makedirs(self.sessions_folder, exist_ok=True)
        os.makedirs(self.chroma_db_path, exist_ok=True)
        
        self._validate_config()
    
    def _validate_config(self):
        """Validate the configuration."""
        if not os.path.isdir(self.pdf_folder):
            logger.warning(f"PDF folder '{self.pdf_folder}' does not exist. Creating it.")
            os.makedirs(self.pdf_folder, exist_ok=True)
        
        if self.model_path and not os.path.exists(self.model_path):
            logger.warning(f"LLM model path '{self.model_path}' does not exist.")
    
    def initialize_models(self):
        """Initialize the embedding model, LLM, and persistent ChromaDB."""
        logger.info("Initializing embedding model...")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        
        if self.model_path and os.path.exists(self.model_path):
            logger.info("Initializing LLM model...")
            self.llm_model = GPT4All(self.model_path)
        else:
            logger.warning("LLM model not available. System will work in embedding-only mode.")
        
        logger.info(f"Initializing persistent ChromaDB at: {self.chroma_db_path}")
        self.client = chromadb.PersistentClient(path=self.chroma_db_path)
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
            logger.info(f"Loaded existing collection '{self.collection_name}' with {self.collection.count()} documents")
        except Exception:
            logger.info(f"Creating new collection '{self.collection_name}'")
            self.collection = self.client.create_collection(name=self.collection_name)
    
    def create_embeddings(self, docs: List[Dict], reset_collection: bool = False):
        """Create embeddings and store them in persistent ChromaDB."""
        if not self.embedding_model:
            raise RuntimeError("Embedding model not initialized. Call initialize_models() first.")
        
        if not docs:
            logger.info("No new documents to process")
            return
        
        # Reset collection if requested
        if reset_collection:
            try:
                self.client.delete_collection(name=self.collection_name)
                logger.info(f"Deleted existing collection '{self.collection_name}'")
            except Exception as e:
                logger.warning(f"Could not delete collection: {e}")
            
            self.collection = self.client.create_collection(name=self.collection_name)
            logger.info(f"Created new collection '{self.collection_name}'")
        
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
                
                try:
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
                            ids.append(f"{filename}_{chunk_idx}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
                            metadatas.append({
                                "filename": filename,
                                "chunk_idx": chunk_idx,
                                "chunk_length": len(chunk),
                                "processed_at": datetime.now().isoformat()
                            })
                    
                    # Store in ChromaDB
                    if documents:
                        self.collection.add(
                            documents=documents,
                            embeddings=embeddings,
                            ids=ids,
                            metadatas=metadatas
                        )
                        processed_chunks += len(documents)
                        
                        if processed_chunks % 50 == 0 or processed_chunks == total_chunks:
                            logger.info(f"  Processed {processed_chunks}/{total_chunks} chunks")
                
                except Exception as e:
                    logger.error(f"Error processing batch for {filename}: {e}")
                    continue
        
        logger.info(f"Successfully stored {processed_chunks} chunks in persistent ChromaDB")
        logger.info(f"Total documents in collection: {self.collection.count()}")
    
    def setup_database(self, force_reprocess: bool = False):
        """Complete setup: initialize models, process PDFs, and create embeddings."""
        logger.info("Setting up RAG system...")
        
        self.initialize_models()
        docs = self.document_processor.process_pdfs(force_reprocess, self.collection)
        
        if docs:
            self.create_embeddings(docs, reset_collection=force_reprocess)
            logger.info("✅ Database setup complete!")
            return True
        else:
            logger.info("ℹ️  No new documents to process")
            return True
    
    def start_conversation(self, session_id: Optional[str] = None):
        """Start a new conversation session."""
        self.memory.start_new_session(session_id)
        return self.memory.session_id
    
    def load_conversation(self, session_id: str):
        """Load an existing conversation session."""
        session_file = os.path.join(self.sessions_folder, f"{session_id}.json")
        if os.path.exists(session_file):
            self.memory.load_session(session_file)
            logger.info(f"Loaded conversation session: {session_id}")
            return True
        else:
            logger.warning(f"Session file not found: {session_file}")
            return False
    
    def save_conversation(self):
        """Save the current conversation session."""
        if self.memory.session_id:
            session_file = os.path.join(self.sessions_folder, f"{self.memory.session_id}.json")
            self.memory.save_session(session_file)
            logger.info(f"Saved conversation session: {self.memory.session_id}")
    
    def list_sessions(self) -> List[Dict]:
        """List all saved conversation sessions."""
        sessions = []
        if not os.path.exists(self.sessions_folder):
            return sessions
        
        for filename in os.listdir(self.sessions_folder):
            if filename.endswith('.json'):
                session_path = os.path.join(self.sessions_folder, filename)
                try:
                    with open(session_path, 'r', encoding='utf-8') as f:
                        session_data = json.load(f)
                    
                    sessions.append({
                        "session_id": session_data.get('session_id', filename[:-5]),
                        "start_time": session_data.get('start_time'),
                        "exchanges": len(session_data.get('conversation_history', [])),
                        "file_path": session_path
                    })
                except Exception as e:
                    logger.warning(f"Could not load session {filename}: {e}")
        
        return sorted(sessions, key=lambda x: x['start_time'] or '', reverse=True)
    
    def _detect_follow_up_question(self, question: str) -> bool:
        """Detect if this is a follow-up question that needs conversation context."""
        follow_up_indicators = [
            "what about", "how about", "and", "also", "furthermore", "additionally",
            "can you tell me more", "elaborate", "explain further", "what else",
            "continue", "more details", "expand on", "tell me about that",
            "it", "this", "that", "they", "them", "those", "these"
        ]
        
        question_lower = question.lower()
        return any(indicator in question_lower for indicator in follow_up_indicators)
    
    def _enhance_query_with_context(self, question: str) -> str:
        """Enhance the search query with conversation context for better retrieval."""
        if not self.memory.conversation_history:
            return question
        
        # Get recent topics to add context to the search
        recent_topics = self.memory.get_recent_topics(2)
        if recent_topics:
            # Combine current question with recent context for better search
            context_keywords = " ".join(recent_topics[-1].split()[:5])  # Last 5 words from recent question
            enhanced_query = f"{question} {context_keywords}"
            return enhanced_query
        
        return question
    
    def search_documents(self, query: str, top_k: int = 5) -> Dict:
        """Search documents without generating an answer (useful for embedding-only mode)."""
        if not self.collection:
            return {"error": "Database not initialized. Please run setup first."}
        
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k
            )
            
            if not results['documents'][0]:
                return {
                    "query": query,
                    "results": [],
                    "total_found": 0
                }
            
            search_results = []
            for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
                search_results.append({
                    "rank": i + 1,
                    "content": doc,
                    "filename": metadata.get('filename', 'Unknown'),
                    "chunk_idx": metadata.get('chunk_idx', 0),
                    "chunk_length": metadata.get('chunk_length', len(doc))
                })
            
            return {
                "query": query,
                "results": search_results,
                "total_found": len(search_results)
            }
        
        except Exception as e:
            logger.error(f"Error searching documents: {e}")
            return {"error": str(e)}
    
    def ask(self, question: str, top_k: int = 5, max_context_length: int = 2500) -> Dict:
        """Ask a question with conversation context and LLM generation."""
        if not self.collection:
            return {"error": "Database not initialized. Please run setup first."}
        
        # Check for simple inputs that should receive quick responses
        question_lower = question.lower().strip()
        simple_inputs = {
            "thank you", "thanks", "thank", "ty", 
            "more", "go on", "continue", "elaborate", "explain more",
            "ok", "okay", "yes", "no", "maybe",
            "hi", "hello", "hey", "greetings",
            "goodbye", "bye", "exit", "quit",
            "please", "pls", "plz",
            "good", "great", "awesome", "excellent",
            "cool", "nice", "wonderful", "perfect"
        }
        
        # Check if the question is a simple input or very short
        if question_lower in simple_inputs or len(question.strip().split()) <= 2 and any(word in question_lower for word in simple_inputs):
            quick_responses = {
                "thank you": "You're welcome! Let me know if you need any more information.",
                "thanks": "You're welcome! Feel free to ask more questions.",
                "thank": "You're welcome!",
                "ty": "You're welcome!",
                "more": "What specific aspect would you like to know more about?",
                "go on": "What topic would you like me to elaborate on?",
                "continue": "What would you like to explore further?",
                "elaborate": "Could you clarify what you'd like me to elaborate on?",
                "explain more": "What specific part would you like me to explain in more detail?",
                "ok": "Okay, let me know if you'd like to know more about anything.",
                "okay": "Okay, feel free to ask if you have more questions.",
                "yes": "Great! What else would you like to know?",
                "no": "Okay, is there something else I can help you with?",
                "maybe": "Let me know if you'd like more information on this topic.",
                "hi": "Hello! How can I assist you today?",
                "hello": "Hello! How can I help you?",
                "hey": "Hi there! How can I assist you?",
                "greetings": "Greetings! What can I help you with?",
                "goodbye": "Goodbye! Feel free to come back if you have more questions.",
                "bye": "Bye! Don't hesitate to return if you need help.",
                "exit": "Exit received. Feel free to come back anytime.",
                "quit": "Quit received. You can return anytime you need help.",
                "please": "I'm here to help! What would you like to know?",
                "pls": "I'm here to help! How can I assist you?",
                "plz": "I'm here to help! What can I do for you?",
                "good": "I'm glad you think so! Is there anything else I can help with?",
                "great": "Great! What else would you like to explore?",
                "awesome": "Awesome! Let me know if there's more you'd like to know.",
                "excellent": "Excellent! How else can I assist you?",
                "cool": "Cool! What else interests you?",
                "nice": "Nice! Is there more you'd like to discuss?",
                "wonderful": "Wonderful! How can I further assist you?",
                "perfect": "Perfect! What else can I help you with?"
            }
            
            # Find the most appropriate response
            response = "Got it! How else can I assist you?"
            for simple_input in simple_inputs:
                if simple_input in question_lower:
                    response = quick_responses.get(simple_input, response)
                    break
            
            # Add to conversation memory
            self.memory.add_exchange(question, response)
            return {
                "answer": response,
                "sources": [],
                "context_length": 0,
                "is_follow_up": False,
                "session_id": self.memory.session_id,
                "llm_available": True
            }
        
        # If no LLM model, return search results only
        if not self.llm_model:
            search_results = self.search_documents(question, top_k)
            if "error" in search_results:
                return search_results
            
            return {
                "answer": "LLM model not available. Here are the relevant document sections:",
                "search_results": search_results["results"],
                "sources": [{"filename": r["filename"], "chunk_idx": r["chunk_idx"]} for r in search_results["results"]],
                "llm_available": False
            }
        
        # Detect if this is a follow-up question
        is_follow_up = self._detect_follow_up_question(question)
        
        # Enhance query for better retrieval if it's a follow-up
        search_query = self._enhance_query_with_context(question) if is_follow_up else question
        
        # Retrieve relevant chunks
        try:
            results = self.collection.query(
                query_texts=[search_query],
                n_results=top_k
            )
        except Exception as e:
            logger.error(f"Error querying ChromaDB: {e}")
            return {"error": str(e)}
        
        if not results['documents'][0]:
            answer = "I couldn't find relevant information in the documents to answer your question."
            self.memory.add_exchange(question, answer)
            return {
                "answer": answer,
                "sources": [],
                "context_length": 0,
                "is_follow_up": is_follow_up,
                "llm_available": True
            }
        
        # Combine context from documents
        context_parts = []
        context_length = 0
        sources = []
        
        for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
            if context_length + len(doc) > max_context_length:
                break
            
            context_parts.append(f"[Document {i+1}: {metadata['filename']}]\n{doc}")
            context_length += len(doc)
            sources.append({
                "filename": metadata['filename'],
                "chunk_idx": metadata['chunk_idx']
            })
        
        document_context = "\n\n".join(context_parts)
        
        # Get conversation context
        conversation_context = self.memory.get_conversation_context()
        
        # Build the prompt
        if conversation_context and is_follow_up:
            prompt = f"""You are having a detailed conversation about documents. Use both the conversation history and document context to provide a comprehensive, well-structured answer to the current question.

Conversation History:
{conversation_context}

Document Context:
{document_context}

Current Question: {question}

Instructions:
- If this question refers to previous parts of our conversation (using words like "it", "that", "this"), use the conversation history to understand what they're referring to
- Answer based on both the conversation context and the document information
- Provide a detailed, comprehensive answer with specific information from the context
- Structure your response logically with clear explanations
- If the context contains multiple relevant points, elaborate on each appropriately
- Include relevant examples or specifics if available in the context
- Be conversational and refer back to previous discussion when relevant
- If the question can't be answered from either source, say so clearly and explain why
- Ensure your answer is thorough while staying grounded in the provided context

Answer:"""
        else:
            prompt = f"""Based on the following document context, provide a comprehensive, detailed, and well-structured answer to the question. Your response should be thorough, informative, and directly address the question using the provided information.

Document Context:
{document_context}

Question: {question}

Instructions:
- Provide a detailed answer with specific information from the context
- Structure your response logically with clear explanations
- If the context contains multiple relevant points, elaborate on each appropriately
- Include relevant examples or specifics if available in the context
- If the context doesn't contain enough information to fully answer the question, explain what information is missing and what can be inferred from the available data
- Ensure your answer is comprehensive while staying grounded in the provided context
- Use clear, professional language while maintaining an informative tone

Answer:"""
        
        # Generate response
        try:
            response = self.llm_model.generate(prompt, max_tokens=1024, temp=0.7)
            answer = response.strip()
            
            # Add to conversation memory
            self.memory.add_exchange(
                question, 
                answer, 
                sources, 
                {
                    "is_follow_up": is_follow_up,
                    "search_query": search_query,
                    "used_conversation_context": bool(conversation_context and is_follow_up)
                }
            )
            
            return {
                "answer": answer,
                "sources": sources,
                "context_length": context_length,
                "is_follow_up": is_follow_up,
                "session_id": self.memory.session_id,
                "llm_available": True
            }
        
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {"error": f"Error generating response: {e}"}
    
    def get_database_stats(self) -> Dict:
        """Get statistics about the database and collections."""
        if not self.collection:
            return {"error": "Database not initialized"}
        
        try:
            total_docs = self.collection.count()
            
            # Get unique filenames
            all_metadata = self.collection.get()['metadatas']
            unique_files = set(meta.get('filename', 'Unknown') for meta in all_metadata)
            
            return {
                "total_chunks": total_docs,
                "unique_files": len(unique_files),
                "files": list(unique_files),
                "collection_name": self.collection_name,
                "database_path": self.chroma_db_path,
                "embedding_model": self.embedding_model_name,
                "llm_available": self.llm_model is not None
            }
        except Exception as e:
            return {"error": str(e)}
    
    def get_conversation_summary(self) -> Dict:
        """Get a summary of the current conversation."""
        if not self.memory.conversation_history:
            return {"message": "No conversation history"}
        
        return {
            "session_id": self.memory.session_id,
            "start_time": self.memory.start_time.isoformat() if self.memory.start_time else None,
            "total_exchanges": len(self.memory.conversation_history),
            "recent_topics": self.memory.get_recent_topics(5)
        }
    
    def clear_conversation(self):
        """Clear the current conversation history."""
        self.memory.conversation_history = []
        logger.info("Conversation history cleared")