# -*- coding: utf-8 -*-
"""
=============================================================================
RERANKER.PY - Re-ranking dengan Cross-Encoder
=============================================================================

File ini mengimplementasikan two-stage retrieval dengan Cross-Encoder.

APA ITU TWO-STAGE RETRIEVAL?
============================
Stage 1: Retrieve banyak kandidat (cepat, akurasi sedang)
         → Gunakan FAISS/BM25, ambil 10-20 dokumen

Stage 2: Re-rank kandidat (lambat, akurasi tinggi)
         → Gunakan Cross-Encoder, pilih 3-5 dokumen terbaik

KENAPA PAKAI CROSS-ENCODER?
============================
- Bi-Encoder (FAISS): Encode query dan doc TERPISAH, bandingkan
  → Cepat tapi kurang akurat

- Cross-Encoder: Encode query + doc BERSAMAAN
  → Lambat tapi sangat akurat

Cross-Encoder melihat interaksi antara query dan dokumen secara langsung,
sehingga bisa menangkap nuansa yang terlewat oleh bi-encoder.

=============================================================================
"""

import torch  # Library deep learning PyTorch
from sentence_transformers import CrossEncoder  # Cross-Encoder model
from typing import List, Dict, Any  # Type hints
import logging  # Untuk logging/debugging

# Setup logger
logger = logging.getLogger(__name__)


class DocumentReranker:
    """
    ==========================================================================
    CLASS: DocumentReranker
    ==========================================================================
    
    Re-ranker menggunakan Cross-Encoder untuk meningkatkan presisi retrieval.
    
    Model yang digunakan: MS MARCO MiniLM
    - Dilatih pada dataset MS MARCO (passage ranking)
    - Optimal untuk task question-answering
    
    Contoh penggunaan:
        reranker = DocumentReranker()
        reranked = reranker.rerank("What is Tesla?", documents, top_k=3)
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Inisialisasi Cross-Encoder re-ranker.
        
        Parameters:
        -----------
        model_name : str
            Nama model dari HuggingFace. Options:
            
            - "cross-encoder/ms-marco-MiniLM-L-6-v2"
              → 6 layer, cepat (~22MB), akurasi baik
              
            - "cross-encoder/ms-marco-MiniLM-L-12-v2"  
              → 12 layer, lebih lambat, akurasi lebih baik
              
        Note: Model akan didownload otomatis saat pertama kali digunakan.
        """
        # Deteksi device: gunakan GPU jika tersedia
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        
        logger.info(f"Loading Cross-Encoder: {model_name} on {self.device}")
        
        try:
            # Load model Cross-Encoder
            # Model ini menerima pasangan (query, document) dan output skor
            self.model = CrossEncoder(model_name, device=self.device)
            logger.info("Cross-Encoder loaded successfully")
        except Exception as e:
            logger.error(f"Error loading Cross-Encoder: {e}")
            self.model = None
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], 
               top_k: int = 3) -> List[Dict[str, Any]]:
        """
        =======================================================================
        METHOD UTAMA: Re-rank dokumen menggunakan Cross-Encoder
        =======================================================================
        
        Proses:
        1. Buat pasangan (query, document) untuk setiap dokumen
        2. Cross-Encoder menilai setiap pasangan → skor relevance
        3. Sort berdasarkan skor
        4. Ambil top_k dokumen terbaik
        
        Parameters:
        -----------
        query : str
            Pertanyaan dari user
            
        documents : List[Dict]
            List dokumen kandidat (dari retriever)
            Harus memiliki key 'document' yang berisi dict dengan 'original_content'
            
        top_k : int
            Jumlah dokumen terbaik yang dikembalikan
            
        Returns:
        --------
        List[Dict]
            Dokumen yang sudah di-rerank dengan skor baru
        """
        # Handle kasus kosong
        if not documents:
            return []
        
        # Fallback jika model gagal load
        if self.model is None:
            logger.warning("Cross-Encoder not available, returning original order")
            return documents[:top_k]
        
        try:
            # STEP 1: Buat pasangan query-document
            # Format: [[query, doc1], [query, doc2], [query, doc3], ...]
            pairs = []
            for doc in documents:
                # Ambil konten dokumen
                content = doc['document'].get('original_content', '')
                if not content:
                    content = doc['document'].get('processed_content', '')
                pairs.append([query, content])
            
            # STEP 2: Prediksi skor dengan Cross-Encoder
            # Model akan return skor untuk setiap pasangan
            # Skor tinggi = sangat relevan, skor rendah = tidak relevan
            scores = self.model.predict(pairs)
            
            # STEP 3: Gabungkan dokumen dengan skor baru
            scored_docs = []
            for doc, score in zip(documents, scores):
                scored_doc = doc.copy()  # Copy agar tidak mengubah original
                scored_doc['rerank_score'] = float(score)  # Skor dari Cross-Encoder
                scored_doc['original_score'] = doc.get('score', 0)  # Skor asli (RRF)
                scored_docs.append(scored_doc)
            
            # STEP 4: Sort berdasarkan skor re-ranking (descending)
            scored_docs.sort(key=lambda x: x['rerank_score'], reverse=True)
            
            # STEP 5: Update rank dan tambahkan marker
            for i, doc in enumerate(scored_docs, 1):
                doc['rank'] = i  # Rank baru setelah re-ranking
                doc['fusion_type'] = 'reranked'  # Tandai sudah di-rerank
            
            logger.info(f"Re-ranked {len(documents)} documents, returning top {top_k}")
            
            # Return top_k dokumen terbaik
            return scored_docs[:top_k]
            
        except Exception as e:
            logger.error(f"Re-ranking error: {e}")
            # Fallback: return dokumen original
            return documents[:top_k]
    
    def get_scores(self, query: str, documents: List[Dict[str, Any]]) -> List[float]:
        """
        Method helper untuk mendapatkan skor tanpa mengubah dokumen.
        
        Berguna untuk:
        - Analisis dan debugging
        - Melihat distribusi skor
        - Membandingkan skor berbagai dokumen
        
        Parameters:
        -----------
        query : str
            Pertanyaan user
            
        documents : List[Dict]
            List dokumen untuk dinilai
            
        Returns:
        --------
        List[float]
            Skor Cross-Encoder untuk setiap dokumen
        """
        # Fallback jika tidak ada dokumen atau model
        if not documents or self.model is None:
            return [0.0] * len(documents)
        
        # Buat pasangan query-document
        pairs = []
        for doc in documents:
            content = doc['document'].get('original_content', '')
            pairs.append([query, content])
        
        # Return skor sebagai list Python
        return self.model.predict(pairs).tolist()
