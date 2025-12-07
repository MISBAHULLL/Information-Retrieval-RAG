import numpy as np
from typing import List, Dict, Any
import logging
import faiss


logger = logging.getLogger(__name__)

class DocumentRetriever:
    def __init__(self, indexer):
        self.indexer = indexer
        self.embedder = indexer.embedder

    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve top-k relevant documents"""
        if self.indexer.index is None or not self.indexer.documents:
            logger.error("Index not initialized")
            return []

        try:
            # Encode query
            query_embedding = self.embedder.embed_queries([query])

            if query_embedding.size == 0:
                logger.error("Query embedding failed")
                return []

            # Normalize for cosine similarity
            faiss.normalize_L2(query_embedding)

            # Search in index
            scores, indices = self.indexer.index.search(query_embedding.astype('float32'), k)

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.indexer.documents) and idx >= 0:
                    doc = self.indexer.documents[idx]
                    results.append({
                        'document': doc,
                        'score': float(score),
                        'rank': len(results) + 1
                    })

            logger.info(f"Retrieved {len(results)} documents for query: {query[:50]}...")
            return results

        except Exception as e:
            logger.error(f"Error during retrieval: {e}")
            import traceback
            traceback.print_exc()
            return []
