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
        
        # Conversation state tracking to prevent loops
        self.last_response_time = None
        self.recent_responses = []  # Track recent responses to detect loops
        self.recent_questions = []  # Track recent questions to detect patterns
        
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
            "continue", "more details", "expand on", "tell me about that"
        ]
        
        question_lower = question.lower()
        # Only consider pronouns as follow-up indicators if they're not the entire question
        pronouns = ["it", "this", "that", "they", "them", "those", "these"]
        
        # Check for follow-up indicators
        has_indicator = any(indicator in question_lower for indicator in follow_up_indicators)
        
        # Check for pronouns only if the question is more than just the pronoun
        has_pronoun = any(pronoun == question_lower for pronoun in pronouns)
        has_pronoun_context = any(f" {pronoun} " in question_lower or question_lower.startswith(f"{pronoun} ") or question_lower.endswith(f" {pronoun}") for pronoun in pronouns) and len(question.split()) > 1
        
        return has_indicator or has_pronoun_context

    def _has_response_loop_pattern(self) -> bool:
        """Check if recent questions and responses form a loop pattern."""
        if len(self.recent_questions) < 3:
            return False
            
        # Check if questions are cycling through similar topics
        question_patterns = []
        for q in self.recent_questions:
            # Extract key terms from questions
            words = set(q.split())
            # Remove common stop words to focus on content words
            stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "must", "can", "this", "that", "these", "those", "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them"}
            content_words = words - stop_words
            question_patterns.append(content_words)
        
        # Check for repeating patterns in the recent questions
        if len(question_patterns) >= 4:
            # Check if first half matches second half (indicating a cycle)
            mid = len(question_patterns) // 2
            first_half = question_patterns[:mid]
            second_half = question_patterns[mid:mid*2]
            
            # If the halves are similar, it's likely a loop
            if len(first_half) == len(second_half):
                similarity_count = 0
                for i in range(len(first_half)):
                    if first_half[i] == second_half[i]:
                        similarity_count += 1
                if similarity_count >= len(first_half) * 0.6:  # 60% threshold
                    return True
        
        # Check for response patterns
        if len(self.recent_responses) >= 3:
            # Check if responses have similar beginnings or are too repetitive
            response_beginnings = [resp[:20] for resp in self.recent_responses if resp]
            unique_beginnings = set(response_beginnings)
            
            # If most responses start the same way, it might be a loop
            if len(unique_beginnings) <= max(1, len(self.recent_responses) * 0.4):  # Same beginning in 60%+ of responses
                return True
        
        return False

    def _remove_self_repetitive_content(self, text: str) -> str:
        """Remove repetitive paragraphs/phrases within a single response."""
        if not text:
            return text
            
        # Split text into paragraphs (separated by double newlines or multiple newlines)
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        # If we only have one paragraph, split by sentences
        if len(paragraphs) <= 1:
            import re
            # Split text into sentences
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            # Remove duplicate sentences
            seen_sentences = set()
            unique_sentences = []
            for sent in sentences:
                # Clean sentence for comparison (remove extra whitespace)
                clean_sent = ' '.join(sent.split())
                if clean_sent and clean_sent.lower() not in seen_sentences:
                    seen_sentences.add(clean_sent.lower())
                    unique_sentences.append(sent)
            
            return '. '.join(unique_sentences) + '.' if unique_sentences else text
        
        # For multiple paragraphs, remove duplicate paragraphs
        seen_paragraphs = set()
        unique_paragraphs = []
        for para in paragraphs:
            # Clean paragraph for comparison
            clean_para = ' '.join(para.split())
            if clean_para and clean_para.lower() not in seen_paragraphs:
                seen_paragraphs.add(clean_para.lower())
                unique_paragraphs.append(para)
        
        return '\n\n'.join(unique_paragraphs)

    def _extract_relevant_info_from_context(self, question: str, context: str) -> str:
        """Extract relevant information from context when LLM fails to do so."""
        if not context.strip():
            return "The answer is not available in the provided context."
        
        # Split context into chunks
        context_parts = context.split('[Document ')
        relevant_parts = []
        
        question_lower = question.lower()
        
        # Look for context parts that mention key terms from the question
        for part in context_parts:
            if part.strip():
                part_lower = part.lower()
                # Check if question terms appear in this part
                question_words = question_lower.split()
                matches = sum(1 for word in question_words if len(word) > 3 and word in part_lower)  # Only count meaningful words
                
                if matches > 0 or any(q_word in part_lower for q_word in question_words if len(q_word) > 3):
                    relevant_parts.append(part.strip())
        
        if relevant_parts:
            # Return the most relevant parts
            return "Based on the documents: " + " ".join(relevant_parts[:2])  # Return first 2 relevant parts
        else:
            return "The answer is not available in the provided context."

    def _is_repetitive_response(self, current_question: str) -> bool:
        """Check if the conversation is becoming repetitive."""
        if len(self.memory.conversation_history) < 2:
            return False
            
        # Check if the current question is similar to previous ones (indicating a loop)
        recent_questions = [exchange['question'] for exchange in self.memory.conversation_history[-3:]]
        
        for prev_question in recent_questions:
            # Simple similarity check - if questions are similar (80% overlap in words)
            current_words = set(current_question.lower().split())
            prev_words = set(prev_question.lower().split())
            
            if current_words and prev_words:
                common_words = current_words.intersection(prev_words)
                similarity = len(common_words) / max(len(current_words), len(prev_words))
                
                if similarity > 0.7:  # If 70% of words overlap
                    return True
        
        # Check if recent answers are repetitive
        recent_answers = [exchange['answer'] for exchange in self.memory.conversation_history[-3:]]
        
        for i in range(len(recent_answers) - 1):
            if recent_answers[i] == recent_answers[i + 1]:
                return True  # Two consecutive identical answers
                
        return False

    def _would_be_repetitive(self, current_question: str, proposed_answer: str) -> bool:
        """Check if adding this answer would create a repetitive pattern."""
        if len(self.memory.conversation_history) < 1:
            return False
            
        # Check if the proposed answer is very similar to the last answer
        last_exchange = self.memory.conversation_history[-1]
        last_answer = last_exchange['answer']
        
        # Calculate similarity between proposed answer and last answer
        last_words = set(last_answer.lower().split())
        proposed_words = set(proposed_answer.lower().split())
        
        if last_words and proposed_words:
            common_words = last_words.intersection(proposed_words)
            similarity = len(common_words) / max(len(last_words), len(proposed_words))
            
            # If 80% of words overlap, consider it repetitive
            if similarity > 0.8:
                return True
        
        # Check if this would create a pattern of similar questions getting similar answers
        recent_exchanges = self.memory.conversation_history[-2:]
        for exchange in recent_exchanges:
            # Check question similarity
            prev_question = exchange['question']
            current_q_words = set(current_question.lower().split())
            prev_q_words = set(prev_question.lower().split())
            
            if current_q_words and prev_q_words:
                q_similarity = len(current_q_words.intersection(prev_q_words)) / max(len(current_q_words), len(prev_q_words))
                
                # If question is similar and answer would also be similar, it's repetitive
                prev_answer = exchange['answer']
                prev_a_words = set(prev_answer.lower().split())
                proposed_a_words = set(proposed_answer.lower().split())
                
                if prev_a_words and proposed_a_words:
                    a_similarity = len(proposed_a_words.intersection(prev_a_words)) / max(len(proposed_a_words), len(prev_a_words))
                    
                    if q_similarity > 0.7 and a_similarity > 0.7:
                        return True
        
        # Check for repetitive redirect phrases that indicate a loop
        redirect_patterns = [
            "going in circles", "could you clarify", "ask your question", 
            "different way", "perhaps ask", "in another way", 
            "focus on a specific", "repetitive", "similar",
            "going in circles", "round and round", "spinning"
        ]
        
        proposed_lower = proposed_answer.lower()
        last_lower = last_answer.lower()
        
        # If both answers contain redirect patterns, consider it repetitive
        has_current_redirect = any(pattern in proposed_lower for pattern in redirect_patterns)
        has_last_redirect = any(pattern in last_lower for pattern in redirect_patterns)
        
        if has_current_redirect and has_last_redirect:
            return True
            
        return False
    
    def _enhance_query_with_context(self, question: str) -> str:
        """Enhance the search query with conversation context for better retrieval."""
        if not self.memory.conversation_history:
            return question
        
        # Only enhance if this is genuinely a follow-up based on context
        recent_topics = self.memory.get_recent_topics(2)
        if recent_topics:
            # Only add context if the current question seems to be related to recent topics
            question_lower = question.lower()
            recent_context = recent_topics[-1].lower()
            
            # Check if question refers to previous content using pronouns or related terms
            context_indicators = ["it", "this", "that", "these", "those", "mentioned", "above", "previous"]
            has_context_ref = any(indicator in question_lower for indicator in context_indicators)
            
            if has_context_ref:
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
        
        # Check for potential repetitive responses to prevent loops
        if self._is_repetitive_response(question) or self._has_response_loop_pattern():
            return {
                "answer": "I notice we might be going in circles. Could you clarify or ask your question in a different way? I'm here to help with specific information from the documents.",
                "sources": [],
                "context_length": 0,
                "is_follow_up": False,
                "session_id": self.memory.session_id,
                "llm_available": True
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
            prompt = f"""You are an assistant answering questions based only on the retrieved documents provided below.

Instructions:
- Only use information found in the retrieved documents.
- Do not include information from outside knowledge or make up facts.
- If the answer cannot be found in the documents, respond with: "The answer is not available in the provided context."
- When referencing information, stay true to the original wording and meaning.
- Do not create or fake code snippets, examples, or data unless they are explicitly in the documents.
- Use the conversation history only to understand context, but do not generate answers based on it alone.

Conversation History:
{conversation_context}

Retrieved Documents:
{document_context}

Current Question: {question}

Answer:"""
        else:
            prompt = f"""You are an assistant answering questions based only on the retrieved documents provided below.

Instructions:
- Only use information found in the retrieved documents.
- Do not include information from outside knowledge or make up facts.
- If the answer cannot be found in the documents, respond with: "The answer is not available in the provided context."
- When referencing information, stay true to the original wording and meaning.
- Do not create or fake code snippets, examples, or data unless they are explicitly in the documents.

Retrieved Documents:
{document_context}

User Question:
{question}

Answer:"""
        
        # Generate response
        try:
            response = self.llm_model.generate(prompt, max_tokens=1024, temp=0.7)
            answer = response.strip()
            
            # Remove self-repetitive content within the answer
            answer = self._remove_self_repetitive_content(answer)
            
            # Check for hallucination - if response indicates no info in context but we have context
            if "not available in the provided context" in answer.lower() and document_context.strip():
                # Attempt to extract information from documents anyway
                answer = self._extract_relevant_info_from_context(question, document_context)
            
            # Check if this answer would be repetitive before adding to memory
            if self._would_be_repetitive(question, answer):
                # Generate a different type of response to break the loop
                answer = "I notice we might be going in circles. Let me try to approach this differently. Could you perhaps ask your question in another way or focus on a specific aspect you'd like to explore?"
            
            # Track recent questions and responses to prevent loops
            self.recent_questions.append(question.lower().strip())
            self.recent_responses.append(answer.lower().strip())
            
            # Keep only the last 5 exchanges to detect patterns
            if len(self.recent_questions) > 5:
                self.recent_questions = self.recent_questions[-5:]
            if len(self.recent_responses) > 5:
                self.recent_responses = self.recent_responses[-5:]
            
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