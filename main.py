#!/usr/bin/env python3
"""
RAG News System - Final Project Main Script
"""

import os
import sys
import pickle
import logging
from datetime import datetime

# Add src to path
sys.path.append('src')

from src.config import Config
from src.preprocessor import TextPreprocessor
from src.indexer import FAISSIndexer      # Updated import
from src.retriever import DocumentRetriever
from src.llm import FlanT5SmallLLM        # Updated import
from src.rag_pipeline import RAGPipeline

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

config = Config()

def setup_environment():
    """Create necessary directories"""
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    logger.info("✅ Environment setup completed")

def print_banner():
    print("🚀 RAG News System - Final Project")
    print("===================================")
    print(f"📊 Embedding: {config.EMBEDDING_MODEL}")
    print(f"🤖 Generator: {config.LLM_MODEL}")
    print(f"🕒 Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

def initialize_system():
    """Initialize all system components"""
    print("🔄 INITIALIZING SYSTEM COMPONENTS...")

    # 1. Preprocessing
    print("📊 Step 1: Preprocessing data...")
    preprocessor = TextPreprocessor()

    if not os.path.exists(config.PROCESSED_PATH):
        print("   Processing dataset...")
        articles = preprocessor.process_dataset(
            config.DATA_PATH,
            config.PROCESSED_PATH,
            max_docs=config.MAX_DOCUMENTS
        )

        # Show processing statistics
        stats = preprocessor.get_processing_stats(articles)
        print(f"   ✅ Processed {stats['total_articles']} articles")
        print(f"   📁 Categories: {stats['categories_count']}")
    else:
        with open(config.PROCESSED_PATH, 'rb') as f:
            articles = pickle.load(f)
        print(f"   ✅ Loaded {len(articles)} preprocessed articles")

    if not articles:
        print("❌ No articles available. Exiting.")
        return None

    # 2. Indexing
    print("🔍 Step 2: Building search index...")
    indexer = FAISSIndexer(model_name=config.EMBEDDING_MODEL)

    index_exists = os.path.exists(os.path.join(config.INDEX_PATH, 'index.faiss'))

    if not index_exists:
        print("   Building FAISS index...")
        indexer.build_index(articles, config.INDEX_PATH)
    else:
        if indexer.load_index(config.INDEX_PATH):
            print("   ✅ FAISS index loaded successfully")
        else:
            print("   🔄 Rebuilding index...")
            indexer.build_index(articles, config.INDEX_PATH)

    # 3. Initialize RAG Pipeline
    print("🤖 Step 3: Loading language models...")
    retriever = DocumentRetriever(indexer)
    llm = FlanT5SmallLLM(config.LLM_MODEL)
    rag_pipeline = RAGPipeline(retriever, llm)

    print("✅ System initialization completed!")
    return rag_pipeline

