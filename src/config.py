# -*- coding: utf-8 -*-
"""Konfigurasi Sistem RAG - Semua pengaturan dalam satu tempat."""

import os

class Config:
    """Pengaturan sistem RAG."""
    
    # PATHS
    DATA_PATH = "data/raw/News_Category_Dataset_v3.json"
    PROCESSED_PATH = "data/processed/processed_articles.pkl"
    INDEX_PATH = "data/processed/faiss_index"

    # MODEL SETTINGS
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL = "models/flan-t5-small"

    # PROCESSING SETTINGS
    MAX_DOCUMENTS = 1000
    CHUNK_SIZE = 200
    CHUNK_OVERLAP = 50
    TOP_K = 3
    
    # HYBRID SEARCH SETTINGS
    USE_HYBRID_SEARCH = True
    BM25_WEIGHT = 0.5
    FAISS_WEIGHT = 0.5
    RRF_K = 60
    
    # RE-RANKING SETTINGS
    USE_RERANKER = True
    RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANK_TOP_K = 10
    
    # GENERATION SETTINGS
    MAX_LENGTH = 200
    TEMPERATURE = 0.7


config = Config()
