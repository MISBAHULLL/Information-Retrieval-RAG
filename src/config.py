# -*- coding: utf-8 -*-
"""
=============================================================================
CONFIG.PY - Konfigurasi Sistem RAG
=============================================================================

File ini berisi semua pengaturan sistem RAG dalam satu tempat terpusat.
Dengan mengubah nilai di sini, Anda bisa mengontrol:
- Lokasi file data
- Model yang digunakan
- Parameter retrieval dan generation

Panduan untuk pemula:
- Jangan ubah struktur class Config
- Cukup ubah nilai variabel sesuai kebutuhan
- Restart program setelah mengubah konfigurasi

=============================================================================
"""

import os  # Library untuk operasi sistem file

class Config:
    """
    Class Config menyimpan semua pengaturan sistem.
    Gunakan: config = Config() lalu akses config.NAMA_VARIABEL
    """
    
    # =========================================================================
    # PATHS - Lokasi File Data
    # =========================================================================
    
    # Lokasi dataset mentah (JSON dari HuffPost)
    # Format: setiap baris adalah satu artikel berita
    DATA_PATH = "data/raw/News_Category_Dataset_v3.json"
    
    # Lokasi file artikel yang sudah diproses (pickle format)
    # File ini dibuat otomatis saat pertama kali menjalankan sistem
    PROCESSED_PATH = "data/processed/processed_articles.pkl"
    
    # Lokasi folder untuk menyimpan index FAISS dan BM25
    # Berisi: index.faiss, documents.pkl, bm25_data.pkl
    INDEX_PATH = "data/processed/faiss_index"

    # =========================================================================
    # MODEL SETTINGS - Pengaturan Model AI
    # =========================================================================
    
    # Model untuk membuat embeddings (vektor representasi teks)
    # Options:
    # - "sentence-transformers/all-MiniLM-L6-v2" (384 dimensi, cepat)
    # - "sentence-transformers/all-mpnet-base-v2" (768 dimensi, lebih akurat)
    # - "BAAI/bge-small-en-v1.5" (state-of-the-art)
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Lokasi model LLM (Language Model) yang sudah didownload lokal
    # Harus berisi: pytorch_model.bin, tokenizer.json, config.json
    LLM_MODEL = "models/flan-t5-small"

    # =========================================================================
    # PROCESSING SETTINGS - Pengaturan Pemrosesan Data
    # =========================================================================
    
    # Jumlah maksimum dokumen yang akan diproses dari dataset
    # Semakin besar = coverage lebih luas, tapi butuh lebih banyak RAM
    # Rekomendasi: 300-500 untuk demo, 5000+ untuk produksi
    MAX_DOCUMENTS = 1000
    
    # Ukuran chunk (potongan) teks dalam karakter
    # Teks panjang akan dipotong menjadi bagian-bagian ini
    CHUNK_SIZE = 200
    
    # Overlap antar chunk dalam karakter
    # Overlap membantu menjaga konteks antar potongan
    CHUNK_OVERLAP = 50

    
    # Jumlah dokumen teratas yang dikembalikan sebagai hasil akhir
    # Semakin besar = lebih banyak konteks, tapi LLM bisa bingung
    # Rekomendasi: 3-5 untuk flan-t5-small
    TOP_K = 3
    
    # =========================================================================
    # HYBRID SEARCH SETTINGS - Pengaturan Pencarian Hybrid
    # =========================================================================
    
    # Aktifkan/nonaktifkan hybrid search (FAISS + BM25)
    # True = gunakan kombinasi semantic + keyword search
    # False = hanya gunakan FAISS semantic search
    USE_HYBRID_SEARCH = True
    
    # Bobot untuk BM25 dalam fusion (0.0 - 1.0)
    # Semakin tinggi = lebih mengandalkan keyword matching
    BM25_WEIGHT = 0.5
    
    # Bobot untuk FAISS dalam fusion (0.0 - 1.0)
    # Semakin tinggi = lebih mengandalkan semantic matching
    FAISS_WEIGHT = 0.5
    
    # Konstanta k untuk Reciprocal Rank Fusion
    # Nilai standar: 60 (dari paper asli)
    # Mengontrol seberapa cepat skor menurun dengan rank
    RRF_K = 60
    
    # =========================================================================
    # RE-RANKING SETTINGS - Pengaturan Re-ranking
    # =========================================================================
    
    # Aktifkan/nonaktifkan Cross-Encoder re-ranking
    # True = proses 2 tahap (retrieve banyak, lalu re-rank)
    # False = langsung ambil TOP_K dari retriever
    USE_RERANKER = True
    
    # Model Cross-Encoder untuk re-ranking
    # Options:
    # - "cross-encoder/ms-marco-MiniLM-L-6-v2" (cepat, akurasi baik)
    # - "cross-encoder/ms-marco-MiniLM-L-12-v2" (lebih lambat, lebih akurat)
    RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # Jumlah kandidat yang di-retrieve sebelum re-ranking
    # Harus lebih besar dari TOP_K
    # Semakin besar = lebih akurat tapi lebih lambat
    RERANK_TOP_K = 10
    
    # =========================================================================
    # GENERATION SETTINGS - Pengaturan Generasi Jawaban
    # =========================================================================
    
    # Panjang maksimum jawaban dalam token
    # 1 token ≈ 0.75 kata dalam bahasa Inggris
    MAX_LENGTH = 200
    
    # Temperature untuk generasi (0.0 - 1.0)
    # 0.0 = deterministik, selalu output sama
    # 1.0 = sangat kreatif/random
    # Untuk QA, gunakan nilai rendah (0.1-0.3) untuk konsistensi
    TEMPERATURE = 0.7


# Buat instance global untuk digunakan di seluruh program
# Cara pakai: from src.config import config
config = Config()
