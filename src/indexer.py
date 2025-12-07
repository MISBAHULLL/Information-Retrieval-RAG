import faiss
import pickle
import numpy as np
from typing import List, Dict, Any
import os
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

class FAISSIndexer:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize FAISS indexer with SentenceTransformer embedder"""
        try:
            from .embedder import SentenceTransformerEmbedder
            self.embedder = SentenceTransformerEmbedder(model_name)
            self.index = None
            self.documents = []
            logger.info(f"Initialized FAISS indexer with model: {model_name}")
        except Exception as e:
            logger.error(f"Error initializing embedder: {e}")
            raise

    def build_index(self, documents: List[Dict[str, Any]], save_dir: str):
        """Build FAISS index from documents"""
        if not documents:
            logger.error("No documents provided for indexing")
            return

        logger.info(f"Building index with {len(documents)} documents...")

        try:
            # Extract texts for embedding
            texts = [doc['processed_content'] for doc in documents]

            # Generate embeddings
            logger.info("Generating embeddings...")
            embeddings = self.embedder.embed_documents(texts)

            if embeddings.size == 0:
                logger.error("No embeddings generated")
                return

            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)

            # Create FAISS index
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)
            self.index.add(embeddings.astype('float32'))

            self.documents = documents

            # Save index and documents
            os.makedirs(save_dir, exist_ok=True)
            faiss.write_index(self.index, os.path.join(save_dir, 'index.faiss'))

            with open(os.path.join(save_dir, 'documents.pkl'), 'wb') as f:
                pickle.dump(documents, f)

            logger.info(f"✅ Index built successfully with {len(documents)} documents")
            logger.info(f"✅ Index saved to {save_dir}")

        except Exception as e:
            logger.error(f"Error building index: {e}")
            raise

    def load_index(self, save_dir: str):
        """Load existing FAISS index"""
        try:
            index_path = os.path.join(save_dir, 'index.faiss')
            documents_path = os.path.join(save_dir, 'documents.pkl')

            if not os.path.exists(index_path) or not os.path.exists(documents_path):
                logger.error(f"Index files not found in {save_dir}")
                return False

            self.index = faiss.read_index(index_path)

            with open(documents_path, 'rb') as f:
                self.documents = pickle.load(f)

            logger.info(f"✅ Index loaded successfully with {len(self.documents)} documents")
            return True

        except Exception as e:
            logger.error(f"Error loading index: {e}")
            return False
