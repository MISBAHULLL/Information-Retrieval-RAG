#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
MAIN.PY - Entry Point Sistem RAG
=============================================================================

File ini adalah titik masuk utama untuk menjalankan sistem RAG.

YANG DILAKUKAN SAAT STARTUP:
============================
1. Setup environment (buat folder jika belum ada)
2. Load/preprocess dataset
3. Build/load FAISS + BM25 index
4. Initialize retriever (hybrid atau standard)
5. Initialize reranker (jika diaktifkan)
6. Initialize LLM (Flan-T5)
7. Mulai loop interaktif tanya-jawab

CARA MENJALANKAN:
=================
    python main.py

CARA KELUAR:
============
    Ketik 'exit', 'quit', atau 'q'

=============================================================================
"""

import os  # Operasi file system
import sys  # Akses system
import pickle  # Serialisasi object
import logging  # Logging untuk debugging
from datetime import datetime  # Untuk timestamp

# Fix encoding untuk Windows console
# Mencegah error saat print karakter unicode
if sys.platform == 'win32':
    os.system('')

# Tambahkan folder src ke Python path
# Ini memungkinkan import dari folder src
sys.path.append('src')

# =============================================================================
# IMPORT KOMPONEN RAG
# =============================================================================
from src.config import Config  # Konfigurasi sistem
from src.preprocessor import TextPreprocessor  # Preprocessing teks
from src.indexer import FAISSIndexer  # FAISS + BM25 indexing
from src.retriever import DocumentRetriever  # FAISS-only retriever
from src.hybrid_retriever import HybridRetriever  # Hybrid retriever
from src.reranker import DocumentReranker  # Cross-Encoder reranker
from src.llm import FlanT5SmallLLM  # Generator (Flan-T5)
from src.rag_pipeline import RAGPipeline  # Orchestrator utama

# =============================================================================
# SETUP LOGGING
# =============================================================================
# Level INFO akan menampilkan info penting tanpa terlalu verbose
logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Buat instance config global
config = Config()


def setup_environment():
    """
    Membuat folder yang diperlukan jika belum ada.
    
    Folder yang dibuat:
    - data/raw/     → untuk dataset mentah
    - data/processed/ → untuk data yang sudah diproses
    """
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    logger.info("[OK] Environment setup completed")


def print_banner():
    """
    Menampilkan banner informasi saat startup.
    
    Menampilkan:
    - Model embedding yang digunakan
    - Model LLM yang digunakan
    - Status Hybrid Search (enabled/disabled)
    - Status Re-ranking (enabled/disabled)
    - Waktu mulai
    """
    print("RAG News System - Final Project")
    print("=" * 50)
    print(f"Embedding: {config.EMBEDDING_MODEL}")
    print(f"Generator: {config.LLM_MODEL}")
    
    # Status fitur-fitur
    print(f"Hybrid Search: {'Enabled (FAISS + BM25)' if config.USE_HYBRID_SEARCH else 'Disabled (FAISS only)'}")
    print(f"Re-ranking: {'Enabled (Cross-Encoder)' if config.USE_RERANKER else 'Disabled'}")
    
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()


def initialize_system():
    """
    ==========================================================================
    FUNGSI UTAMA: Inisialisasi semua komponen sistem RAG
    ==========================================================================
    
    Alur inisialisasi:
    1. Preprocessing - load/process dataset
    2. Indexing - build/load FAISS + BM25 index
    3. Component Setup - retriever, reranker, LLM, pipeline
    
    Returns:
    --------
    RAGPipeline atau None
        Pipeline yang siap digunakan, atau None jika gagal
    """
    print("\n[INIT] INITIALIZING SYSTEM COMPONENTS...")

    # =========================================================================
    # STEP 1: Preprocessing Data
    # =========================================================================
    print("\n[1/3] Preprocessing data...")
    preprocessor = TextPreprocessor()

    # Cek apakah data sudah diproses sebelumnya
    if not os.path.exists(config.PROCESSED_PATH):
        # Proses dataset dari awal
        print("   Processing dataset...")
        articles = preprocessor.process_dataset(
            config.DATA_PATH,       # Lokasi dataset mentah
            config.PROCESSED_PATH,  # Lokasi output
            max_docs=config.MAX_DOCUMENTS  # Batasi jumlah dokumen
        )

        # Tampilkan statistik
        stats = preprocessor.get_processing_stats(articles)
        print(f"   [OK] Processed {stats['total_articles']} articles")
        print(f"   Categories: {stats['categories_count']}")
    else:
        # Load data yang sudah diproses
        with open(config.PROCESSED_PATH, 'rb') as f:
            articles = pickle.load(f)
        print(f"   [OK] Loaded {len(articles)} preprocessed articles")

    # Validasi: pastikan ada artikel
    if not articles:
        print("[ERROR] No articles available. Exiting.")
        return None

    # =========================================================================
    # STEP 2: Building/Loading Search Index
    # =========================================================================
    print("\n[2/3] Building search index...")
    indexer = FAISSIndexer(model_name=config.EMBEDDING_MODEL)

    # Cek apakah index sudah ada
    index_exists = os.path.exists(os.path.join(config.INDEX_PATH, 'index.faiss'))

    if not index_exists:
        # Build index baru
        print("   Building FAISS index...")
        indexer.build_index(articles, config.INDEX_PATH)
    else:
        # Load index yang sudah ada
        if indexer.load_index(config.INDEX_PATH):
            print("   [OK] FAISS index loaded successfully")
        else:
            # Jika load gagal, rebuild
            print("   Rebuilding index...")
            indexer.build_index(articles, config.INDEX_PATH)

    # =========================================================================
    # STEP 3: Initialize RAG Components
    # =========================================================================
    print("\n[3/3] Loading language models...")
    
    # ----- RETRIEVER -----
    # Pilih retriever berdasarkan konfigurasi
    if config.USE_HYBRID_SEARCH:
        # Hybrid Retriever: FAISS + BM25 dengan RRF fusion
        print("   Using Hybrid Retriever (FAISS + BM25)...")
        retriever = HybridRetriever(
            indexer=indexer,
            bm25_index=indexer.bm25,            # BM25 dari indexer
            tokenized_corpus=indexer.tokenized_corpus,  # Corpus untuk BM25
            bm25_weight=config.BM25_WEIGHT,     # Bobot BM25
            faiss_weight=config.FAISS_WEIGHT,   # Bobot FAISS
            rrf_k=config.RRF_K                  # Konstanta RRF
        )
    else:
        # Standard Retriever: FAISS only
        print("   Using Standard Retriever (FAISS only)...")
        retriever = DocumentRetriever(indexer)
    
    # ----- RERANKER -----
    # Initialize reranker jika diaktifkan
    reranker = None
    if config.USE_RERANKER:
        print("   Loading Cross-Encoder Re-ranker...")
        # Model akan didownload otomatis saat pertama kali
        reranker = DocumentReranker(model_name=config.RERANKER_MODEL)
    
    # ----- LLM -----
    # Load Flan-T5 model dari lokal
    llm = FlanT5SmallLLM(config.LLM_MODEL)
    
    # ----- RAG PIPELINE -----
    # Gabungkan semua komponen menjadi satu pipeline
    rag_pipeline = RAGPipeline(retriever, llm, reranker=reranker)

    print("\n[SUCCESS] System initialization completed!")
    return rag_pipeline


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    """
    Blok ini dijalankan saat file di-execute langsung (python main.py)
    Tidak dijalankan saat file di-import oleh file lain.
    """
    
    # Setup environment
    setup_environment()
    
    # Tampilkan banner
    print_banner()
    
    # Initialize semua komponen
    rag_pipeline = initialize_system()
    
    # Validasi inisialisasi
    if rag_pipeline is None:
        print("[ERROR] System initialization failed. Exiting.")
        sys.exit(1)
    
    # =========================================================================
    # LOOP INTERAKTIF TANYA-JAWAB
    # =========================================================================
    print("\n" + "=" * 50)
    print("RAG System Ready! Ask your questions.")
    print("Type 'exit' or 'quit' to stop.")
    print("=" * 50 + "\n")
    
    # Loop utama
    while True:
        try:
            # Minta input dari user
            question = input("\nYour question: ").strip()
            
            # Cek perintah keluar
            if question.lower() in ['exit', 'quit', 'q']:
                print("\nGoodbye!")
                break
            
            # Skip jika input kosong
            if not question:
                continue
            
            # ================================================================
            # PROSES PERTANYAAN
            # ================================================================
            # Panggil RAG pipeline untuk mendapatkan jawaban
            result = rag_pipeline.ask(question, k=config.TOP_K)
            
            # Tampilkan jawaban
            print(f"\nAnswer: {result['answer']}")
            print(f"Time: {result['processing_time']}")
            
        except KeyboardInterrupt:
            # Handle Ctrl+C
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            # Handle error lainnya
            logger.error(f"Error: {e}")
            print(f"\n[ERROR] {e}")
