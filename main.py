import os
import json
import logging
from typing import List, Dict, Tuple, Optional
from datetime import datetime
from pathlib import Path

from modules.rag_system import CompletePersistentRAGSystem
from modules.utils import setup_logging

# Configure logging
setup_logging()
logger = logging.getLogger(__name__)


def interactive_setup():
    """Interactive setup for the RAG system."""
    print("🚀 RAG System Setup")
    print("===================")
    
    rag = CompletePersistentRAGSystem()
    
    # Check if database already exists
    rag.initialize_models()
    stats = rag.get_database_stats()
    
    if "error" not in stats and stats.get("total_chunks", 0) > 0:
        print(f"📊 Existing database found:")
        print(f"   • {stats['total_chunks']} chunks from {stats['unique_files']} files")
        print(f"   • Files: {', '.join(stats['files'])}")
        
        choice = input("\n🔄 Do you want to (r)efresh the database or (k)eep existing? [k]: ").lower()
        force_reprocess = choice.startswith('r')
    else:
        print("📁 No existing database found. Setting up new database...")
        force_reprocess = True
    
    # Setup database
    success = rag.setup_database(force_reprocess)
    
    if success:
        final_stats = rag.get_database_stats()
        print(f"\n✅ Setup complete!")
        print(f"   • {final_stats['total_chunks']} chunks ready")
        print(f"   • Database saved to: {final_stats['database_path']}")
        
        # Ask if user wants to start chatting
        if input("\n💬 Start interactive chat now? [y]: ").lower() != 'n':
            interactive_chat(rag)
    else:
        print("❌ Setup failed!")


def interactive_chat(rag_system: CompletePersistentRAGSystem = None):
    """Interactive chat interface for the RAG system."""
    if rag_system is None:
        rag = CompletePersistentRAGSystem()
        rag.initialize_models()
    else:
        rag = rag_system
    
    stats = rag.get_database_stats()
    if "error" in stats or stats.get("total_chunks", 0) == 0:
        print("❌ No documents found. Please run setup first.")
        return
    
    print(f"\n🤖 RAG Chat System")
    print(f"==================")
    print(f"📚 Loaded: {stats['total_chunks']} chunks from {stats['unique_files']} files")
    print(f"🤖 LLM: {'Available' if stats['llm_available'] else 'Not available (search-only mode)'}")
    
    # Check for existing sessions
    sessions = rag.list_sessions()
    if sessions:
        print(f"\n💾 Found {len(sessions)} previous sessions:")
        for i, session in enumerate(sessions[:5], 1):
            print(f"   {i}. {session['session_id']} ({session['exchanges']} exchanges)")
        
        choice = input("\nLoad previous session? Enter number or press Enter for new: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(sessions):
            session_to_load = sessions[int(choice) - 1]
            if rag.load_conversation(session_to_load['session_id']):
                print(f"✅ Loaded session: {session_to_load['session_id']}")
            else:
                rag.start_conversation()
        else:
            rag.start_conversation()
    else:
        rag.start_conversation()
    
    print(f"\n💬 Session: {rag.memory.session_id}")
    print("Commands: 'help', 'stats', 'sessions', 'summary', 'save', 'clear', 'quit'")
    print("-" * 60)
    
    while True:
        try:
            question = input("\n🧑 You: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                break
            elif question.lower() == 'help':
                print("""
📖 Available Commands:
   • help     - Show this help
   • stats    - Database statistics  
   • sessions - List saved sessions
   • summary  - Conversation summary
   • save     - Save conversation
   • clear    - Clear conversation history
   • quit     - Exit chat
""")
                continue
            elif question.lower() == 'stats':
                stats = rag.get_database_stats()
                print(f"\n📊 Database Statistics:")
                print(f"   • Total chunks: {stats.get('total_chunks', 0)}")
                print(f"   • Unique files: {stats.get('unique_files', 0)}")
                print(f"   • Collection: {stats.get('collection_name', 'N/A')}")
                print(f"   • Database path: {stats.get('database_path', 'N/A')}")
                continue
            elif question.lower() == 'sessions':
                sessions = rag.list_sessions()
                if sessions:
                    print(f"\n💾 Saved Sessions ({len(sessions)}):")
                    for session in sessions[:10]:
                        print(f"   • {session['session_id']} - {session['exchanges']} exchanges")
                else:
                    print("\n💾 No saved sessions found")
                continue
            elif question.lower() == 'summary':
                summary = rag.get_conversation_summary()
                if "message" in summary:
                    print(f"\n📊 {summary['message']}")
                else:
                    print(f"\n📊 Conversation Summary:")
                    print(f"   • Session: {summary.get('session_id', 'N/A')}")
                    print(f"   • Exchanges: {summary.get('total_exchanges', 0)}")
                    print(f"   • Recent topics: {summary.get('recent_topics', [])}")
                continue
            elif question.lower() == 'save':
                rag.save_conversation()
                print("💾 Conversation saved!")
                continue
            elif question.lower() == 'clear':
                rag.clear_conversation()
                print("🔄 Conversation history cleared!")
                continue
            elif not question:
                continue
            
            print("🤖 Thinking...")
            result = rag.ask(question)
            
            if "error" in result:
                print(f"❌ Error: {result['error']}")
            else:
                answer = result['answer']
                sources = result.get('sources', [])
                is_follow_up = result.get('is_follow_up', False)
                llm_available = result.get('llm_available', True)
                
                print(f"\n🤖 Assistant: {answer}")
                
                if sources:
                    print(f"\n📚 Sources ({len(sources)} documents):")
                    for i, source in enumerate(sources[:3], 1):
                        print(f"   {i}. {source['filename']} (chunk {source['chunk_idx']})")
                    if len(sources) > 3:
                        print(f"   ... and {len(sources) - 3} more")
                
                if is_follow_up:
                    print("🔗 (Follow-up question detected)")
                
                if not llm_available:
                    print("ℹ️  (Search-only mode - LLM not available)")
                
                # Show search results if LLM not available
                if "search_results" in result:
                    print(f"\n🔍 Search Results:")
                    for i, res in enumerate(result["search_results"][:2], 1):
                        print(f"   {i}. {res['filename']} - {res['content'][:100]}...")
        
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    # Save conversation before exiting
    rag.save_conversation()
    print(f"\n💾 Conversation saved: {rag.memory.session_id}")
    print("👋 Goodbye!")


def main():
    """Main entry point with menu system."""
    print("🚀 Complete Persistent RAG System")
    print("==================================")
    print("1. 🔧 Setup/Refresh Database")
    print("2. 💬 Start Chat")
    print("3. 📊 View Database Stats")
    print("4. 💾 Manage Sessions")
    print("5. ❌ Exit")
    
    while True:
        try:
            choice = input("\nSelect option [1-5]: ").strip()
            
            if choice == '1':
                interactive_setup()
            
            elif choice == '2':
                rag = CompletePersistentRAGSystem()
                rag.initialize_models()
                stats = rag.get_database_stats()
                
                if "error" in stats or stats.get("total_chunks", 0) == 0:
                    print("❌ No database found. Please run setup first (option 1).")
                else:
                    interactive_chat(rag)
            
            elif choice == '3':
                rag = CompletePersistentRAGSystem()
                rag.initialize_models()
                stats = rag.get_database_stats()
                
                if "error" in stats:
                    print(f"❌ Error: {stats['error']}")
                else:
                    print(f"\n📊 Database Statistics:")
                    print(f"   • Total chunks: {stats['total_chunks']}")
                    print(f"   • Unique files: {stats['unique_files']}")
                    print(f"   • Files: {', '.join(stats['files']) if stats['files'] else 'None'}")
                    print(f"   • Collection: {stats['collection_name']}")
                    print(f"   • Database path: {stats['database_path']}")
                    print(f"   • Embedding model: {stats['embedding_model']}")
                    print(f"   • LLM available: {stats['llm_available']}")
            
            elif choice == '4':
                rag = CompletePersistentRAGSystem()
                sessions = rag.list_sessions()
                
                if not sessions:
                    print("💾 No saved sessions found.")
                else:
                    print(f"\n💾 Saved Sessions ({len(sessions)}):")
                    for i, session in enumerate(sessions, 1):
                        print(f"   {i}. {session['session_id']}")
                        print(f"      Start: {session['start_time'] or 'Unknown'}")
                        print(f"      Exchanges: {session['exchanges']}")
                        print()
                    
                    manage_choice = input("(d)elete session, (l)oad session, or Enter to return: ").lower()
                    
                    if manage_choice == 'd':
                        try:
                            del_num = int(input("Enter session number to delete: "))
                            if 1 <= del_num <= len(sessions):
                                session_to_delete = sessions[del_num - 1]
                                os.remove(session_to_delete['file_path'])
                                print(f"✅ Deleted session: {session_to_delete['session_id']}")
                            else:
                                print("❌ Invalid session number")
                        except (ValueError, IndexError, OSError) as e:
                            print(f"❌ Error deleting session: {e}")
                    
                    elif manage_choice == 'l':
                        try:
                            load_num = int(input("Enter session number to load: "))
                            if 1 <= load_num <= len(sessions):
                                rag.initialize_models()
                                session_to_load = sessions[load_num - 1]
                                if rag.load_conversation(session_to_load['session_id']):
                                    print(f"✅ Loaded session: {session_to_load['session_id']}")
                                    interactive_chat(rag)
                                else:
                                    print("❌ Failed to load session")
                            else:
                                print("❌ Invalid session number")
                        except (ValueError, IndexError) as e:
                            print(f"❌ Error loading session: {e}")
            
            elif choice == '5':
                print("👋 Goodbye!")
                break
            
            else:
                print("❌ Invalid choice. Please select 1-5.")
        
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


# Example usage functions for programmatic access
def example_setup():
    """Example of setting up the system programmatically."""
    rag = CompletePersistentRAGSystem()
    
    # Setup database
    success = rag.setup_database(force_reprocess=False)
    if success:
        print("✅ Database setup complete!")
        
        # Get stats
        stats = rag.get_database_stats()
        print(f"Database contains {stats['total_chunks']} chunks from {stats['unique_files']} files")
        
        return rag
    else:
        print("❌ Database setup failed!")
        return None


def example_chat():
    """Example of using the chat system programmatically."""
    rag = CompletePersistentRAGSystem()
    rag.initialize_models()
    
    # Start conversation
    session_id = rag.start_conversation()
    print(f"Started session: {session_id}")
    
    # Ask questions
    questions = [
        "What are the main topics covered in the documents?",
        "Can you elaborate on that?",
        "What specific examples are mentioned?"
    ]
    
    for question in questions:
        print(f"\nQ: {question}")
        result = rag.ask(question)
        
        if "error" not in result:
            print(f"A: {result['answer']}")
            if result.get('is_follow_up'):
                print("(Follow-up detected)")
        else:
            print(f"Error: {result['error']}")
    
    # Save conversation
    rag.save_conversation()
    print(f"\nConversation saved: {session_id}")


def example_search_only():
    """Example of using search without LLM generation."""
    rag = CompletePersistentRAGSystem()
    rag.initialize_models()
    
    # Search documents
    query = "machine learning algorithms"
    results = rag.search_documents(query, top_k=3)
    
    if "error" not in results:
        print(f"Found {results['total_found']} results for '{query}':")
        for result in results['results']:
            print(f"\n{result['rank']}. {result['filename']}")
            print(f"   {result['content'][:200]}...")
    else:
        print(f"Search error: {results['error']}")


if __name__ == "__main__":
    # You can also run specific examples:
    # example_setup()
    # example_chat() 
    # example_search_only()
    
    # Or run the interactive menu:
    main()