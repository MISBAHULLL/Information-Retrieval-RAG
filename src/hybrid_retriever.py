# -*- coding: utf-8 -*-
"""
Hybrid Retriever - Combines FAISS semantic search with BM25 keyword search
using Reciprocal Rank Fusion (RRF) for improved retrieval accuracy.
"""

import numpy as np
from typing import List, Dict, Any
import logging
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
import faiss

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid retriever yang menggabungkan:
    - FAISS: Semantic search menggunakan dense embeddings
    - BM25: Keyword search menggunakan term frequency
    
    Hasil digabungkan menggunakan Reciprocal Rank Fusion (RRF).
    """
    
    def __init__(self, indexer, bm25_index=None, tokenized_corpus=None, 
                 bm25_weight=0.5, faiss_weight=0.5, rrf_k=60):
        """
        Args:
            indexer: FAISSIndexer instance dengan index dan documents
            bm25_index: Pre-built BM25Okapi index (optional)
            tokenized_corpus: Tokenized documents for BM25 (optional)
            bm25_weight: Weight untuk BM25 scores (0-1)
            faiss_weight: Weight untuk FAISS scores (0-1)
            rrf_k: Konstanta k untuk RRF formula
        """
        self.indexer = indexer
        self.embedder = indexer.embedder
        self.bm25_weight = bm25_weight
        self.faiss_weight = faiss_weight
        self.rrf_k = rrf_k
        
        # Build atau load BM25 index
        if bm25_index is not None and tokenized_corpus is not None:
            self.bm25 = bm25_index
            self.tokenized_corpus = tokenized_corpus
        else:
            self._build_bm25_index()
        
        logger.info(f"HybridRetriever initialized (BM25 weight: {bm25_weight}, FAISS weight: {faiss_weight})")
    
    def _build_bm25_index(self):
        """Build BM25 index dari documents di indexer"""
        if not self.indexer.documents:
            logger.error("No documents in indexer for BM25 index")
            self.bm25 = None
            self.tokenized_corpus = []
            return
        
        logger.info("Building BM25 index...")
        
        # Tokenize semua documents
        self.tokenized_corpus = []
        for doc in self.indexer.documents:
            # Gunakan processed_content untuk konsistensi dengan FAISS
            text = doc.get('processed_content', doc.get('original_content', ''))
            tokens = self._tokenize(text)
            self.tokenized_corpus.append(tokens)
        
        # Build BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info(f"BM25 index built with {len(self.tokenized_corpus)} documents")
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text untuk BM25"""
        try:
            tokens = word_tokenize(text.lower())
            # Filter short tokens
            tokens = [t for t in tokens if len(t) > 1]
            return tokens
        except Exception as e:
            logger.warning(f"Tokenization error: {e}")
            return text.lower().split()
    
    def _faiss_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """Semantic search menggunakan FAISS"""
        if self.indexer.index is None:
            return []
        
        try:
            # Encode query
            query_embedding = self.embedder.embed_queries([query])
            
            if query_embedding.size == 0:
                return []
            
            # Normalize untuk cosine similarity
            faiss.normalize_L2(query_embedding)
            
            # Search
            scores, indices = self.indexer.index.search(
                query_embedding.astype('float32'), k
            )
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= idx < len(self.indexer.documents):
                    results.append({
                        'index': int(idx),
                        'score': float(score),
                        'document': self.indexer.documents[idx]
                    })
            
            return results
            
        except Exception as e:
            logger.error(f"FAISS search error: {e}")
            return []
    
    def _bm25_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """Keyword search menggunakan BM25"""
        if self.bm25 is None:
            return []
        
        try:
            # Tokenize query
            query_tokens = self._tokenize(query)
            
            if not query_tokens:
                return []
            
            # Get BM25 scores
            scores = self.bm25.get_scores(query_tokens)
            
            # Get top-k indices
            top_indices = np.argsort(scores)[::-1][:k]
            
            results = []
            for idx in top_indices:
                idx = int(idx)
                if scores[idx] > 0 and idx < len(self.indexer.documents):
                    results.append({
                        'index': idx,
                        'score': float(scores[idx]),
                        'document': self.indexer.documents[idx]
                    })
            
            return results
            
        except Exception as e:
            logger.error(f"BM25 search error: {e}")
            return []
    
    def _reciprocal_rank_fusion(self, faiss_results: List[Dict], 
                                 bm25_results: List[Dict], 
                                 k: int) -> List[Dict[str, Any]]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).
        
        Formula: RRF_score = Σ 1/(k + rank)
        
        Dimana k adalah konstanta (biasanya 60) untuk mencegah
        dokumen peringkat tinggi mendominasi terlalu kuat.
        """
        rrf_scores = {}
        doc_map = {}  # Untuk menyimpan document info
        
        # Process FAISS results
        for rank, result in enumerate(faiss_results, 1):
            doc_idx = result['index']
            rrf_score = self.faiss_weight * (1.0 / (self.rrf_k + rank))
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0) + rrf_score
            doc_map[doc_idx] = result['document']
        
        # Process BM25 results
        for rank, result in enumerate(bm25_results, 1):
            doc_idx = result['index']
            rrf_score = self.bm25_weight * (1.0 / (self.rrf_k + rank))
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0) + rrf_score
            doc_map[doc_idx] = result['document']
        
        # Sort by combined RRF score
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Build final results
        results = []
        for rank, (doc_idx, score) in enumerate(sorted_docs[:k], 1):
            results.append({
                'document': doc_map[doc_idx],
                'score': score,
                'rank': rank,
                'fusion_type': 'hybrid_rrf'
            })
        
        return results
    
    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve top-k documents using hybrid search (FAISS + BM25 + RRF).
        
        Args:
            query: User query string
            k: Number of documents to retrieve
            
        Returns:
            List of dicts with 'document', 'score', 'rank' keys
        """
        if not query or not query.strip():
            return []
        
        # Retrieve more candidates for fusion (2x k)
        candidate_k = k * 2
        
        # Get results from both methods
        faiss_results = self._faiss_search(query, candidate_k)
        bm25_results = self._bm25_search(query, candidate_k)
        
        logger.info(f"FAISS found {len(faiss_results)} docs, BM25 found {len(bm25_results)} docs")
        
        # Fallback if one method fails
        if not faiss_results and not bm25_results:
            logger.warning("Both FAISS and BM25 returned no results")
            return []
        
        if not faiss_results:
            logger.warning("FAISS returned no results, using BM25 only")
            return bm25_results[:k]
        
        if not bm25_results:
            logger.warning("BM25 returned no results, using FAISS only")
            return faiss_results[:k]
        
        # Combine using RRF
        combined_results = self._reciprocal_rank_fusion(
            faiss_results, bm25_results, k
        )
        
        logger.info(f"Hybrid search returned {len(combined_results)} documents for: {query[:50]}...")
        
        return combined_results
    
    def get_search_breakdown(self, query: str, k: int = 5) -> Dict[str, Any]:
        """
        Get detailed breakdown of search results from each method.
        Useful for debugging and analysis.
        """
        faiss_results = self._faiss_search(query, k)
        bm25_results = self._bm25_search(query, k)
        hybrid_results = self.retrieve(query, k)
        
        return {
            'query': query,
            'faiss_results': [
                {'title': r['document'].get('original_headline', 'N/A'), 
                 'score': r['score']} 
                for r in faiss_results
            ],
            'bm25_results': [
                {'title': r['document'].get('original_headline', 'N/A'), 
                 'score': r['score']} 
                for r in bm25_results
            ],
            'hybrid_results': [
                {'title': r['document'].get('original_headline', 'N/A'), 
                 'score': r['score']} 
                for r in hybrid_results
            ]
        }
