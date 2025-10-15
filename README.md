# Complete Persistent RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system that enables conversational interactions with PDF documents using local LLMs.

## Table of Contents
- [Overview](#overview)
- [Module Structure](#module-structure)
- [How Modules Work Together](#how-modules-work-together)
- [Setup](#setup)
- [Usage](#usage)
- [Features](#features)

## Overview

This RAG system allows you to interact with your PDF documents using natural language. It processes documents, stores them in a persistent ChromaDB vector database, and enables conversation-based queries with context awareness.

## Module Structure

The system is organized into several modules for better maintainability:

### 1. `main.py`
The main entry point of the application that provides the user interface. Contains:
- Interactive setup and menu system
- Chat interface functions
- Example usage functions

### 2. `modules/conversation.py`
Manages conversation history and context:
- `ConversationMemory` class handles conversation state
- Tracks question-answer exchanges
- Manages session persistence
- Provides context for follow-up questions

### 3. `modules/document_processor.py`
Handles document processing and text extraction:
- `DocumentProcessor` class for PDF processing
- Text extraction from PDFs with proper formatting
- Smart text chunking with sentence boundary detection
- File processing with duplicate detection

### 4. `modules/rag_system.py`
The core RAG system logic:
- `CompletePersistentRAGSystem` class orchestrates the entire system
- Embedding generation and storage
- Query processing and response generation
- Database management (ChromaDB)
- Integration with conversation and document modules

### 5. `modules/config.py`
Configuration management:
- `Config` class handles environment variables
- Centralized configuration loading
- Default values for all settings

### 6. `modules/utils.py`
Utility functions:
- Logging setup
- Shared utility functions

## How Modules Work Together

```
main.py (User Interface)
    ↓
modules/rag_system.py (Orchestration)
    ├── modules/config.py (Configuration)
    ├── modules/conversation.py (Session Management)
    └── modules/document_processor.py (Document Processing)
        ↓
ChromaDB (Persistent Vector Storage)
    ↓
Local LLM (Response Generation)
```

1. **Initialization**: `main.py` initializes `CompletePersistentRAGSystem` which loads config from `Config`
2. **Document Processing**: `DocumentProcessor` processes PDFs and creates embeddings
3. **Storage**: Embeddings are stored in ChromaDB
4. **Interaction**: `ConversationMemory` manages ongoing conversations
5. **Response**: System retrieves relevant documents and generates contextual responses

## Setup

### Prerequisites
- Python 3.8+
- pip,uv
- Tesseract OCR

### Installation Steps

1. Ensure you have Python and pip installed:
   ```bash
   python3 --version
   pip --version
   ```

2. Install Tesseract OCR:
   ```bash
   sudo apt install tesseract-ocr
   ```

3. Install Python venv if not available (Ubuntu/Debian):
   ```bash
   sudo apt install python3.12-venv
   ```

4. Create a Python virtual environment:
   ```bash
   python -m venv .llm
   ```

5. Activate the virtual environment:
   ```bash
   source .llm/bin/activate  # On Linux/Mac
   # or
   .llm\Scripts\activate    # On Windows
   ```

6. Install required dependencies:
   ```bash
  uv pip install -r requirements.txt
   ```

7. Download a model from Hugging Face:
   - Recommended model: [TinyLlama-1.1B-Chat-v1.0-GGUF](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tree/main)
   - Copy the model file to `~/.cache/gpt4all/`

8. Place your PDF documents in the `pdfs/` folder

### Configuration

Create a `.env` file in the root directory to customize settings:

```
PDF_FOLDER=pdfs
CHROMA_COLLECTION=pdf_chunks
MODEL_PATH=/path/to/your/model.gguf
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
EMBEDDING_MODEL=all-MiniLM-L6-v2
SESSIONS_FOLDER=sessions
CHROMA_DB_PATH=./chroma_db
```

## Usage

1. Run the application:
   ```bash
   python main.py
   ```

2. The main menu provides these options:
   - **Setup/Refresh Database**: Process PDFs and create vector database
   - **Start Chat**: Begin a conversation with your documents
   - **View Database Stats**: See information about processed documents
   - **Manage Sessions**: Load, save, or delete conversation sessions
   - **Exit**: Quit the application

3. During a chat session, you can use these commands:
   - `help`: Show available commands
   - `stats`: Show database statistics
   - `sessions`: List saved sessions
   - `summary`: Show conversation summary
   - `save`: Save the current conversation
   - `clear`: Clear conversation history
   - `quit`: Exit chat

## Features

- **Persistent Storage**: Documents stored in ChromaDB for fast retrieval
- **Conversation Memory**: Maintains context across questions
- **Follow-up Detection**: Recognizes and handles follow-up questions
- **Session Management**: Save and restore conversation sessions
- **Multiple PDF Support**: Process and query multiple documents
- **Configurable Settings**: Environment-based configuration
- **Robust Error Handling**: Graceful handling of various error conditions
- **Search-Only Mode**: Fallback when LLM is not available

## Example Workflow

1. Place PDF documents in the `pdfs/` folder
2. Run `python main.py` and select option 1 for setup
3. Select option 2 to start chatting
4. Ask questions about your documents
5. Use conversations context for follow-up questions
6. Save your session when done