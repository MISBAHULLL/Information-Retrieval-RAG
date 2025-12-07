import torch
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)

class SentenceTransformerEmbedder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading SentenceTransformer: {model_name} on {self.device}")

        try:
            self.model = SentenceTransformer(model_name)
            self.model.to(self.device)
            logger.info("✅ SentenceTransformer loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Embed documents for indexing"""
        return self.encode(texts)

    def embed_queries(self, queries: List[str]) -> np.ndarray:
        """Embed queries for retrieval"""
        return self.encode(queries)

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts into embeddings"""
        if not texts:
            return np.array([])

        try:
            embeddings = self.model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            return embeddings
        except Exception as e:
            logger.error(f"Error in encoding: {e}")
            return np.array([])
