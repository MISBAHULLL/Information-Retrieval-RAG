# -*- coding: utf-8 -*-
"""
=============================================================================
HYBRID_RETRIEVER.PY - Pencarian Hybrid (FAISS + BM25)
=============================================================================

File ini mengimplementasikan Hybrid Search yang menggabungkan:
1. FAISS (Semantic Search) - mencari berdasarkan MAKNA
2. BM25 (Keyword Search) - mencari berdasarkan KATA KUNCI

Mengapa perlu digabungkan?
- FAISS bagus untuk: "cara menghemat uang" → menemukan "tips finansial"
- BM25 bagus untuk: "Tesla" → menemukan artikel dengan kata "Tesla" persis

Metode penggabungan: Reciprocal Rank Fusion (RRF)
- Dokumen yang muncul di kedua hasil akan mendapat skor lebih tinggi

=============================================================================
"""

import numpy as np  # Library untuk operasi array/matriks
from typing import List, Dict, Any  # Type hints untuk dokumentasi kode
import logging  # Library untuk mencatat log/debug
from rank_bm25 import BM25Okapi  # Algorithm BM25 untuk keyword search
from nltk.tokenize import word_tokenize  # Memecah kalimat jadi kata-kata
import faiss  # Library Facebook AI untuk similarity search cepat

# Setup logger untuk debugging
logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    ==========================================================================
    CLASS: HybridRetriever
    ==========================================================================
    
    Retriever yang menggabungkan FAISS dan BM25 menggunakan RRF.
    
    Alur kerja:
    1. Terima query dari user
    2. Cari dengan FAISS (semantic) → dapat ranking
    3. Cari dengan BM25 (keyword) → dapat ranking
    4. Gabungkan dengan RRF → dapat ranking final
    5. Return dokumen teratas
    
    Contoh penggunaan:
        retriever = HybridRetriever(indexer)
        results = retriever.retrieve("What is Tesla?", k=3)
    """
    
    def __init__(self, indexer, bm25_index=None, tokenized_corpus=None, 
                 bm25_weight=0.5, faiss_weight=0.5, rrf_k=60):
        """
        Inisialisasi Hybrid Retriever.
        
        Parameters:
        -----------
        indexer : FAISSIndexer
            Object indexer yang sudah berisi FAISS index dan dokumen
            
        bm25_index : BM25Okapi atau None
            Index BM25 yang sudah dibuild (optional, akan dibuat otomatis)
            
        tokenized_corpus : List[List[str]] atau None
            Corpus yang sudah di-tokenize untuk BM25
            
        bm25_weight : float (0.0-1.0)
            Bobot untuk skor BM25 dalam fusion
            
        faiss_weight : float (0.0-1.0)
            Bobot untuk skor FAISS dalam fusion
            
        rrf_k : int
            Konstanta k untuk rumus RRF (default: 60)
        """
        # Simpan referensi ke indexer untuk akses FAISS dan dokumen
        self.indexer = indexer
        
        # Ambil embedder dari indexer untuk encode query
        self.embedder = indexer.embedder
        
        # Simpan parameter bobot untuk fusion
        self.bm25_weight = bm25_weight
        self.faiss_weight = faiss_weight
        self.rrf_k = rrf_k
        
        # Build atau gunakan BM25 index yang sudah ada
        if bm25_index is not None and tokenized_corpus is not None:
            # Gunakan index yang sudah ada (dari indexer.py)
            self.bm25 = bm25_index
            self.tokenized_corpus = tokenized_corpus
        else:
            # Buat index baru
            self._build_bm25_index()
        
        # Log informasi inisialisasi
        logger.info(f"HybridRetriever initialized (BM25: {bm25_weight}, FAISS: {faiss_weight})")
    
    def _build_bm25_index(self):
        """
        Membangun BM25 index dari dokumen di indexer.
        
        BM25 membutuhkan corpus yang sudah di-tokenize (list of list of words).
        Method ini akan:
        1. Ambil semua dokumen dari indexer
        2. Tokenize setiap dokumen
        3. Buat BM25Okapi index
        """
        # Cek apakah ada dokumen
        if not self.indexer.documents:
            logger.error("No documents in indexer for BM25 index")
            self.bm25 = None
            self.tokenized_corpus = []
            return
        
        logger.info("Building BM25 index...")
        
        # Tokenize semua dokumen
        self.tokenized_corpus = []
        for doc in self.indexer.documents:
            # Gunakan processed_content (sudah dibersihkan)
            text = doc.get('processed_content', doc.get('original_content', ''))
            tokens = self._tokenize(text)
            self.tokenized_corpus.append(tokens)
        
        # Buat BM25 index
        # BM25Okapi adalah varian BM25 yang paling umum digunakan
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        logger.info(f"BM25 index built with {len(self.tokenized_corpus)} documents")
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize teks untuk BM25.
        
        Proses:
        1. Lowercase semua huruf
        2. Pecah menjadi kata-kata menggunakan NLTK
        3. Filter kata-kata pendek (< 2 karakter)
        
        Parameters:
        -----------
        text : str
            Teks yang akan di-tokenize
            
        Returns:
        --------
        List[str]
            List kata-kata hasil tokenisasi
        """
        try:
            # Gunakan NLTK word_tokenize untuk tokenisasi yang lebih baik
            tokens = word_tokenize(text.lower())
            # Filter token pendek (biasanya bukan kata bermakna)
            tokens = [t for t in tokens if len(t) > 1]
            return tokens
        except Exception as e:
            # Fallback ke split() jika NLTK gagal
            logger.warning(f"Tokenization error: {e}")
            return text.lower().split()
    
    def _faiss_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """
        Pencarian semantic menggunakan FAISS.
        
        Cara kerja:
        1. Encode query menjadi vector menggunakan embedding model
        2. Normalize vector untuk cosine similarity
        3. Cari k vector terdekat di FAISS index
        4. Return dokumen beserta skor similarity
        
        Parameters:
        -----------
        query : str
            Pertanyaan dari user
            
        k : int
            Jumlah dokumen yang dicari
            
        Returns:
        --------
        List[Dict]
            List dictionary dengan keys: index, score, document
        """
        # Cek apakah FAISS index sudah ada
        if self.indexer.index is None:
            return []
        
        try:
            # STEP 1: Encode query menjadi vector
            # Model SentenceTransformer akan mengubah teks → vector 384 dimensi
            query_embedding = self.embedder.embed_queries([query])
            
            # Cek apakah encoding berhasil
            if query_embedding.size == 0:
                return []
            
            # STEP 2: Normalize vector
            # Normalisasi L2 diperlukan untuk cosine similarity
            # Setelah normalisasi, dot product = cosine similarity
            faiss.normalize_L2(query_embedding)
            
            # STEP 3: Cari di FAISS index
            # search() return: scores (similarity) dan indices (posisi dokumen)
            scores, indices = self.indexer.index.search(
                query_embedding.astype('float32'),  # FAISS butuh float32
                k  # Jumlah hasil yang dicari
            )
            
            # STEP 4: Format hasil
            results = []
            for score, idx in zip(scores[0], indices[0]):
                # Pastikan index valid
                if 0 <= idx < len(self.indexer.documents):
                    results.append({
                        'index': int(idx),  # Posisi dokumen di corpus
                        'score': float(score),  # Skor similarity (0-1)
                        'document': self.indexer.documents[idx]  # Dokumen lengkap
                    })
            
            return results
            
        except Exception as e:
            logger.error(f"FAISS search error: {e}")
            return []
    
    def _bm25_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """
        Pencarian keyword menggunakan BM25.
        
        Cara kerja:
        1. Tokenize query menjadi kata-kata
        2. Hitung skor BM25 untuk setiap dokumen
        3. Sort dan ambil k dokumen teratas
        
        BM25 Formula (simplified):
        score = sum( IDF(term) * TF(term) / (k1 + TF(term)) )
        
        Parameters:
        -----------
        query : str
            Pertanyaan dari user
            
        k : int
            Jumlah dokumen yang dicari
            
        Returns:
        --------
        List[Dict]
            List dictionary dengan keys: index, score, document
        """
        # Cek apakah BM25 index sudah ada
        if self.bm25 is None:
            return []
        
        try:
            # STEP 1: Tokenize query
            query_tokens = self._tokenize(query)
            
            # Cek apakah ada token setelah preprocessing
            if not query_tokens:
                return []
            
            # STEP 2: Hitung skor BM25 untuk semua dokumen
            # get_scores() return array skor untuk setiap dokumen
            scores = self.bm25.get_scores(query_tokens)
            
            # STEP 3: Ambil k dokumen dengan skor tertinggi
            # argsort()[::-1] = sort descending, ambil k pertama
            top_indices = np.argsort(scores)[::-1][:k]
            
            # STEP 4: Format hasil
            results = []
            for idx in top_indices:
                idx = int(idx)
                # Hanya masukkan dokumen dengan skor > 0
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
        Menggabungkan hasil FAISS dan BM25 menggunakan Reciprocal Rank Fusion.
        
        FORMULA RRF:
        RRF_score(d) = sum( weight * 1/(k + rank) )
        
        Dimana:
        - d = dokumen
        - k = konstanta (default 60)
        - rank = posisi dokumen di hasil pencarian (1, 2, 3, ...)
        - weight = bobot untuk masing-masing metode
        
        KENAPA RRF?
        - Simple tapi efektif
        - Dokumen yang muncul di kedua hasil mendapat skor lebih tinggi
        - Tidak perlu normalisasi skor (karena pakai rank)
        
        Parameters:
        -----------
        faiss_results : List[Dict]
            Hasil pencarian FAISS
            
        bm25_results : List[Dict]
            Hasil pencarian BM25
            
        k : int
            Jumlah dokumen final yang diambil
            
        Returns:
        --------
        List[Dict]
            Dokumen teratas setelah fusion
        """
        rrf_scores = {}  # Dictionary: doc_index → rrf_score
        doc_map = {}  # Dictionary: doc_index → document (untuk reference)
        
        # STEP 1: Proses hasil FAISS
        for rank, result in enumerate(faiss_results, 1):  # rank mulai dari 1
            doc_idx = result['index']
            # Rumus RRF: weight * 1/(k + rank)
            rrf_score = self.faiss_weight * (1.0 / (self.rrf_k + rank))
            # Akumulasi skor (jika dokumen muncul di BM25 juga, akan ditambah)
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0) + rrf_score
            doc_map[doc_idx] = result['document']
        
        # STEP 2: Proses hasil BM25
        for rank, result in enumerate(bm25_results, 1):
            doc_idx = result['index']
            rrf_score = self.bm25_weight * (1.0 / (self.rrf_k + rank))
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0) + rrf_score
            doc_map[doc_idx] = result['document']
        
        # STEP 3: Sort berdasarkan RRF score (descending)
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        # STEP 4: Format hasil final
        results = []
        for rank, (doc_idx, score) in enumerate(sorted_docs[:k], 1):
            results.append({
                'document': doc_map[doc_idx],
                'score': score,
                'rank': rank,
                'fusion_type': 'hybrid_rrf'  # Tandai ini hasil hybrid search
            })
        
        return results
    
    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """
        =======================================================================
        METHOD UTAMA: Retrieve dokumen menggunakan hybrid search
        =======================================================================
        
        Alur lengkap:
        1. Cari dengan FAISS (2x k kandidat)
        2. Cari dengan BM25 (2x k kandidat)
        3. Gabungkan dengan RRF
        4. Return k dokumen teratas
        
        Parameters:
        -----------
        query : str
            Pertanyaan dari user
            
        k : int
            Jumlah dokumen yang dikembalikan
            
        Returns:
        --------
        List[Dict]
            List dokumen dengan keys: document, score, rank, fusion_type
        """
        # Validasi input
        if not query or not query.strip():
            return []
        
        # Cari lebih banyak kandidat untuk fusion (2x k)
        # Ini memberikan RRF lebih banyak pilihan untuk digabungkan
        candidate_k = k * 2
        
        # STEP 1: Cari dengan kedua metode
        faiss_results = self._faiss_search(query, candidate_k)
        bm25_results = self._bm25_search(query, candidate_k)
        
        # Log hasil pencarian
        logger.info(f"FAISS: {len(faiss_results)} docs, BM25: {len(bm25_results)} docs")
        
        # STEP 2: Handle kasus edge
        # Jika kedua metode gagal
        if not faiss_results and not bm25_results:
            logger.warning("Both FAISS and BM25 returned no results")
            return []
        
        # Jika hanya salah satu berhasil, gunakan hasil yang ada
        if not faiss_results:
            logger.warning("FAISS returned no results, using BM25 only")
            return bm25_results[:k]
        
        if not bm25_results:
            logger.warning("BM25 returned no results, using FAISS only")
            return faiss_results[:k]
        
        # STEP 3: Gabungkan dengan RRF
        combined_results = self._reciprocal_rank_fusion(
            faiss_results, bm25_results, k
        )
        
        logger.info(f"Hybrid search returned {len(combined_results)} documents")
        
        return combined_results
    
    def get_search_breakdown(self, query: str, k: int = 5) -> Dict[str, Any]:
        """
        Method untuk debugging: lihat hasil dari masing-masing metode.
        
        Berguna untuk:
        - Menganalisis perbedaan FAISS vs BM25
        - Memahami kenapa dokumen tertentu muncul/tidak muncul
        - Tuning bobot fusion
        
        Parameters:
        -----------
        query : str
            Pertanyaan untuk dianalisis
            
        k : int
            Jumlah hasil dari masing-masing metode
            
        Returns:
        --------
        Dict
            Dictionary dengan hasil dari FAISS, BM25, dan Hybrid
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
