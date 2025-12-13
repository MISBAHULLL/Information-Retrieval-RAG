#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG News System - Final Project Main Script
"""

import os
import sys
import pickle
import logging
from datetime import datetime

# Fix encoding for Windows console
if sys.platform == 'win32':
    os.system('')

# Add src to path
sys.path.append('src')

from src.config import Config
from src.preprocessor import TextPreprocessor
from src.indexer import FAISSIndexer
from src.retriever import DocumentRetriever
from src.hybrid_retriever import HybridRetriever
from src.llm import FlanT5SmallLLM
from src.rag_pipeline import RAGPipeline

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

config = Config()

def setup_environment():
    """Create necessary directories"""
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    logger.info("[OK] Environment setup completed")

def print_banner():
    print("RAG News System - Final Project")
    print("=" * 50)
    print(f"Embedding: {config.EMBEDDING_MODEL}")
    print(f"Generator: {config.LLM_MODEL}")
    print(f"Hybrid Search: {'Enabled (FAISS + BM25)' if config.USE_HYBRID_SEARCH else 'Disabled (FAISS only)'}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

def initialize_system():
    """Initialize all system components"""
    print("\n[INIT] INITIALIZING SYSTEM COMPONENTS...")

    # 1. Preprocessing
    print("\n[1/3] Preprocessing data...")
    preprocessor = TextPreprocessor()

    if not os.path.exists(config.PROCESSED_PATH):
        print("   Processing dataset...")
        articles = preprocessor.process_dataset(
            config.DATA_PATH,
            config.PROCESSED_PATH,
            max_docs=config.MAX_DOCUMENTS
        )

        stats = preprocessor.get_processing_stats(articles)
        print(f"   [OK] Processed {stats['total_articles']} articles")
        print(f"   Categories: {stats['categories_count']}")
    else:
        with open(config.PROCESSED_PATH, 'rb') as f:
            articles = pickle.load(f)
        print(f"   [OK] Loaded {len(articles)} preprocessed articles")

    if not articles:
        print("[ERROR] No articles available. Exiting.")
        return None

    # 2. Indexing
    print("\n[2/3] Building search index...")
    indexer = FAISSIndexer(model_name=config.EMBEDDING_MODEL)

    index_exists = os.path.exists(os.path.join(config.INDEX_PATH, 'index.faiss'))

    if not index_exists:
        print("   Building FAISS index...")
        indexer.build_index(articles, config.INDEX_PATH)
    else:
        if indexer.load_index(config.INDEX_PATH):
            print("   [OK] FAISS index loaded successfully")
        else:
            print("   Rebuilding index...")
            indexer.build_index(articles, config.INDEX_PATH)

    # 3. Initialize RAG Pipeline
    print("\n[3/3] Loading language models...")
    
    # Choose retriever based on config
    if config.USE_HYBRID_SEARCH:
        print("   Using Hybrid Retriever (FAISS + BM25)...")
        retriever = HybridRetriever(
            indexer=indexer,
            bm25_index=indexer.bm25,
            tokenized_corpus=indexer.tokenized_corpus,
            bm25_weight=config.BM25_WEIGHT,
            faiss_weight=config.FAISS_WEIGHT,
            rrf_k=config.RRF_K
        )
    else:
        print("   Using Standard Retriever (FAISS only)...")
        retriever = DocumentRetriever(indexer)
    
    llm = FlanT5SmallLLM(config.LLM_MODEL)
    rag_pipeline = RAGPipeline(retriever, llm)

    print("\n[SUCCESS] System initialization completed!")
    return rag_pipeline


if __name__ == "__main__":
    setup_environment()
    print_banner()
    
    rag_pipeline = initialize_system()
    
    if rag_pipeline is None:
        print("[ERROR] System initialization failed. Exiting.")
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("RAG System Ready! Ask your questions.")
    print("Type 'exit' or 'quit' to stop.")
    print("=" * 50 + "\n")
    
    while True:
        try:
            question = input("\nYour question: ").strip()
            
            if question.lower() in ['exit', 'quit', 'q']:
                print("\nGoodbye!")
                break
            
            if not question:
                continue
            
            result = rag_pipeline.ask(question, k=config.TOP_K)
            
            print(f"\nAnswer: {result['answer']}")
            print(f"Time: {result['processing_time']}")
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            logger.error(f"Error: {e}")
            print(f"\n[ERROR] {e}")
