import streamlit as st
import logging
from pathlib import Path
from data_loader import DocumentProcessor
from embed_store import VectorStoreManager
from api import QASystem
from utils.logging_config import configure_logging
import os
from dotenv import load_dotenv

# Load environment variables first
load_dotenv()

# Configure logging
configure_logging()
logger = logging.getLogger(__name__)

# Configuration
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
DOCUMENT_PATH = Path("data/The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND (1).pdf")  # Fixed Path for cross-platform
VECTOR_STORE_DIR = "vector_store"

# Initialize session state to prevent crashes
if "initialized" not in st.session_state:
    st.session_state["initialized"] = False
    st.session_state["qa_system"] = None


def initialize_system():
    """Initialize all components with progress tracking."""
    try:
        with st.spinner("🔄 Initializing system..."):
            # Check if document exists
            if not DOCUMENT_PATH.exists():
                st.error(f"❌ Document not found at {DOCUMENT_PATH}")
                logger.error(f"Document missing: {DOCUMENT_PATH}")
                return
            
            # Initialize components
            processor = DocumentProcessor()
            vs_manager = VectorStoreManager()
            
            if Path(VECTOR_STORE_DIR).exists():
                st.write("🔍 Loading existing vector database...")
                vector_store = vs_manager.load_index(VECTOR_STORE_DIR)
            else:
                st.write("📖 Processing document...")
                chunks = list(processor.process_document(DOCUMENT_PATH))
                
                st.write("🧠 Creating embeddings...")
                vector_store = vs_manager.create_index(chunks, VECTOR_STORE_DIR)
            
            st.write("🤖 Initializing AI assistant...")
            qa_system = QASystem(vector_store, GROQ_API_KEY)
            
            # Store in session state
            st.session_state.qa_system = qa_system
            st.session_state.initialized = True
            
            st.success("✅ System ready!")
            
    except Exception as e:
        logger.exception("System initialization failed")
        st.error(f"❌ Initialization failed: {str(e)}")
        st.stop()


def main():
    st.set_page_config(page_title="Document QA", layout="wide")

    # System initialization if not done already
    if not st.session_state.initialized:
        initialize_system()
    
    # Main interface
    st.title("📚 Document Question Answering System")
    st.markdown("---")
    
    # Chat interface
    prompt = st.chat_input("Ask about the document")
    if prompt:
        # Display user question
        with st.chat_message("user"):
            st.write(prompt)
        
        # Process query
        with st.chat_message("assistant"):
            with st.spinner("🔍 Analyzing document..."):
                try:
                    response = st.session_state.qa_system.query_document(prompt)
                    st.write(response)
                except Exception as e:
                    logger.error(f"Query error: {str(e)}")
                    st.error("⚠️ Failed to process your question. Please try again.")


if __name__ == "__main__":
    main()
