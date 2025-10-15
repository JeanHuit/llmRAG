import os
import logging
from typing import List, Dict
from pypdf import PdfReader
from datetime import datetime

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles PDF processing, text extraction, and chunking."""
    
    def __init__(self, pdf_folder: str, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.pdf_folder = pdf_folder
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks with smart sentence boundary detection."""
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
        """Extract text from a PDF file with improved formatting."""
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
    
    def process_pdfs(self, force_reprocess: bool = False, collection=None) -> List[Dict]:
        """Process all PDFs in the specified folder."""
        docs = []
        pdf_files = [f for f in os.listdir(self.pdf_folder) if f.lower().endswith('.pdf')]
        
        if not pdf_files:
            logger.warning(f"No PDF files found in '{self.pdf_folder}'")
            return docs
        
        logger.info(f"Processing {len(pdf_files)} PDF files...")
        
        # Check which files are already processed if not forcing reprocess
        processed_files = set()
        if not force_reprocess and collection:
            try:
                existing_data = collection.get()
                processed_files = {meta['filename'] for meta in existing_data['metadatas'] if 'filename' in meta}
                logger.info(f"Found {len(processed_files)} already processed files")
            except Exception as e:
                logger.warning(f"Could not check existing files: {e}")
        
        for filename in pdf_files:
            if not force_reprocess and filename in processed_files:
                logger.info(f"Skipping already processed file: {filename}")
                continue
                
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