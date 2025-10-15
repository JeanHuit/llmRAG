import os
import json
import logging
from typing import List, Dict, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class ConversationMemory:
    """Manages conversation history and context."""
    
    def __init__(self, max_history: int = 10, max_context_tokens: int = 2000):
        self.max_history = max_history
        self.max_context_tokens = max_context_tokens
        self.conversation_history = []
        self.session_id = None
        self.start_time = None
    
    def start_new_session(self, session_id: Optional[str] = None):
        """Start a new conversation session."""
        self.session_id = session_id or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.start_time = datetime.now()
        self.conversation_history = []
        logger.info(f"Started new conversation session: {self.session_id}")
    
    def add_exchange(self, question: str, answer: str, sources: List[Dict] = None, metadata: Dict = None):
        """Add a question-answer exchange to the conversation history."""
        exchange = {
            "timestamp": datetime.now().isoformat(),
            "question": question,
            "answer": answer,
            "sources": sources or [],
            "metadata": metadata or {}
        }
        
        self.conversation_history.append(exchange)
        
        # Keep only the most recent exchanges
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
    
    def get_conversation_context(self) -> str:
        """Get formatted conversation history for context."""
        if not self.conversation_history:
            return ""
        
        context_parts = []
        total_length = 0
        
        # Start from most recent and work backwards
        for exchange in reversed(self.conversation_history[:-1]):  # Exclude current question
            exchange_text = f"Previous Q: {exchange['question']}\nPrevious A: {exchange['answer']}\n"
            
            if total_length + len(exchange_text) > self.max_context_tokens:
                break
            
            context_parts.insert(0, exchange_text)
            total_length += len(exchange_text)
        
        return "\n".join(context_parts)
    
    def get_recent_topics(self, num_recent: int = 3) -> List[str]:
        """Extract recent topics/keywords from conversation."""
        if not self.conversation_history:
            return []
        
        recent_questions = [ex['question'] for ex in self.conversation_history[-num_recent:]]
        return recent_questions
    
    def save_session(self, filepath: str):
        """Save conversation session to file."""
        session_data = {
            "session_id": self.session_id,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "conversation_history": self.conversation_history
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(session_data, f, indent=2, ensure_ascii=False)
    
    def load_session(self, filepath: str):
        """Load conversation session from file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            session_data = json.load(f)
        
        self.session_id = session_data['session_id']
        self.start_time = datetime.fromisoformat(session_data['start_time']) if session_data['start_time'] else None
        self.conversation_history = session_data['conversation_history']