# -*- coding: utf-8 -*-
"""Reranker - Re-ranking dengan Cross-Encoder."""

import torch
from sentence_transformers import CrossEncoder
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class DocumentReranker:
    """Re-ranker menggunakan Cross-Encoder untuk meningkatkan presisi retrieval."""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """Inisialisasi Cross-Encoder re-ranker."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        
        logger.info(f"Loading Cross-Encoder: {model_name} on {self.device}")
        
        try:
            self.model = CrossEncoder(model_name, device=self.device)
            logger.info("Cross-Encoder loaded successfully")
        except Exception as e:
            logger.error(f"Error loading Cross-Encoder: {e}")
            self.model = None
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], 
               top_k: int = 3) -> List[Dict[str, Any]]:
        """Re-rank dokumen menggunakan Cross-Encoder."""
        if not documents:
            return []
        
        if self.model is None:
            logger.warning("Cross-Encoder not available, returning original order")
            return documents[:top_k]
        
        try:
            pairs = []
            for doc in documents:
                content = doc['document'].get('original_content', '')
                if not content:
                    content = doc['document'].get('processed_content', '')
                pairs.append([query, content])
            
            scores = self.model.predict(pairs)
            
            scored_docs = []
            for doc, score in zip(documents, scores):
                scored_doc = doc.copy()
                scored_doc['rerank_score'] = float(score)
                scored_doc['original_score'] = doc.get('score', 0)
                scored_docs.append(scored_doc)
            
            scored_docs.sort(key=lambda x: x['rerank_score'], reverse=True)
            
            for i, doc in enumerate(scored_docs, 1):
                doc['rank'] = i
                doc['fusion_type'] = 'reranked'
            
            logger.info(f"Re-ranked {len(documents)} documents, returning top {top_k}")
            return scored_docs[:top_k]
            
        except Exception as e:
            logger.error(f"Re-ranking error: {e}")
            return documents[:top_k]
    
    def get_scores(self, query: str, documents: List[Dict[str, Any]]) -> List[float]:
        """Helper untuk mendapatkan skor tanpa mengubah dokumen."""
        if not documents or self.model is None:
            return [0.0] * len(documents)
        
        pairs = []
        for doc in documents:
            content = doc['document'].get('original_content', '')
            pairs.append([query, content])
        
        return self.model.predict(pairs).tolist()
