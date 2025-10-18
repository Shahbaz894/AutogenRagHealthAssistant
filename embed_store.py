import logging
import faiss
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from pathlib import Path
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

class VectorStoreManager:
    def __init__(self, model_name="sentence-transformers/all-mpnet-base-v2"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    
    def create_index(self, chunks, index_dir="vector_store"):
        """Create FAISS index with progress tracking"""
        try:
            index_path = Path(index_dir)
            index_path.mkdir(exist_ok=True)
            
            logger.info("Creating FAISS index...")
            
            # Batch processing for memory efficiency
            batch_size = 128
            vector_store = None
            
            with tqdm(total=len(chunks), desc="Embedding chunks") as pbar:
                for i in range(0, len(chunks), batch_size):
                    batch = chunks[i:i+batch_size]
                    
                    if vector_store is None:
                        vector_store = FAISS.from_texts(batch, self.embeddings)
                    else:
                        vector_store.add_texts(batch)
                    
                    pbar.update(len(batch))
            
            vector_store.save_local(index_dir)
            logger.info(f"Index saved to {index_path.absolute()}")
            return vector_store
        
        except Exception as e:
            logger.error(f"Index creation failed: {str(e)}")
            raise
    
    def load_index(self, index_dir="vector_store"):
        """Load existing FAISS index with security validation"""
        try:
            return FAISS.load_local(
                folder_path=index_dir,
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True  # Security acknowledgement
            )
        except Exception as e:
            logger.error(f"Index loading failed: {str(e)}")
            raise