import logging
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pathlib import Path

logger = logging.getLogger(__name__)

class DocumentProcessor:
    def __init__(self, chunk_size=512, chunk_overlap=128):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def process_document(self, file_path: str):
        """Process PDF document in memory-efficient batches"""
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                raise FileNotFoundError(f"Document not found: {file_path}")
            
            logger.info(f"Processing document: {file_path.name}")
            
            with fitz.open(file_path) as doc:
                text_buffer = ""
                for page in doc:
                    text_buffer += page.get_text() + "\n"
                    
                    # Process in 100k character batches
                    if len(text_buffer) > 100000:
                        yield from self._process_batch(text_buffer)
                        text_buffer = ""
                
                # Process remaining text
                if text_buffer:
                    yield from self._process_batch(text_buffer)
            
            logger.info(f"Completed processing {file_path.name}")

        except Exception as e:
            logger.error(f"Document processing failed: {str(e)}")
            raise

    def _process_batch(self, text: str):
        """Process a batch of text and yield chunks"""
        try:
            chunks = self.text_splitter.split_text(text)
            logger.debug(f"Generated {len(chunks)} chunks from batch")
            return chunks
        except Exception as e:
            logger.error(f"Chunk processing error: {str(e)}")
            raise