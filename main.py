#!/usr/bin/env python3
"""
RAG System with E5 Embeddings and Flan-T5 Generator
"""

import os
import sys
import pickle
import logging
from datetime import datetime

sys.path.append('src')

from src.config import config
from src.preprocessor import TextPreprocessor
from src.indexer import E5FAISSIndexer
from src.retriever import E5DocumentRetriever
from src.llm import FlanT5LLM
from src.rag_pipeline import FlanRAGPipeline

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def print_banner():
    print("🚀 RAG System - E5 + Flan-T5")
    print("==============================")
    print("📊 Embedding: intfloat/multilingual-e5-base")
    print("🤖 Generator: google/flan-t5-base")
    print(f"🕒 Started: {datetime.now().strftime('%H:%M:%S')}")

def setup_environment():
    """Setup directories"""
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)

    if not os.path.exists(config.DATA_PATH):
        print(f"📁 Please place your dataset at: {config.DATA_PATH}")
        return False
    return True

def initialize_system():
    """Initialize E5 + Flan-T5 system"""
    print("\n🔄 INITIALIZING E5 + FLAN-T5 SYSTEM...")

    # 1. Preprocessing
    print("📊 Step 1: Preprocessing data...")
    preprocessor = TextPreprocessor()

    if not os.path.exists(config.PROCESSED_PATH):
        articles = preprocessor.process_dataset(
            config.DATA_PATH,
            config.PROCESSED_PATH,
            max_docs=config.MAX_DOCUMENTS
        )
    else:
        with open(config.PROCESSED_PATH, 'rb') as f:
            articles = pickle.load(f)
        print(f"✅ Loaded {len(articles)} preprocessed articles")

    if not articles:
        print("❌ No articles processed.")
        return None

    # 2. E5 Indexing
    print("🔍 Step 2: Building E5 search index...")
    indexer = E5FAISSIndexer(model_name=config.EMBEDDING_MODEL)

    if not os.path.exists(os.path.join(config.INDEX_PATH, 'index.faiss')):
        indexer.build_index(articles, config.INDEX_PATH)
    else:
        indexer.load_index(config.INDEX_PATH)

    # 3. Initialize Flan-T5 RAG
    print("🤖 Step 3: Loading Flan-T5 generator...")
    retriever = E5DocumentRetriever(indexer)
    llm = FlanT5LLM(config.LLM_MODEL)
    rag_pipeline = FlanRAGPipeline(retriever, llm)

    print("✅ E5 + Flan-T5 RAG System ready!")
    return rag_pipeline

def run_demo(rag_pipeline):
    """Run interactive demo"""
    print("\n🎯 INTERACTIVE DEMO")
    print("==================")

    example_questions = [
        "What are the latest developments in climate change policy?",
        "How is artificial intelligence being used in healthcare?",
        "What economic trends are emerging currently?",
        "Tell me about recent advancements in renewable energy",
    ]

    print("💡 Example questions:")
    for i, q in enumerate(example_questions, 1):
        print(f"   {i}. {q}")

    print("\n💬 Type your questions below (or 'quit' to exit):")

    while True:
        try:
            question = input("\n🤔 Question: ").strip()

            if question.lower() in ['quit', 'exit', 'q']:
                break
            elif not question:
                continue

            print("🔄 Processing with E5 + Flan-T5...")
            result = rag_pipeline.ask(question, k=config.TOP_K)

            print(f"\n📝 ANSWER: {result['answer']}")
            print(f"\n🔗 SOURCES ({result['num_retrieved']} articles):")

            for i, doc in enumerate(result['retrieved_documents'], 1):
                doc_data = doc['document']
                print(f"   {i}. 📰 {doc_data['original_headline']}")
                print(f"      🏷️  Category: {doc_data['category']}")
                print(f"      ⭐ Relevance: {doc['score']:.3f}")
                if len(doc_data['original_content']) > 100:
                    print(f"      📄 {doc_data['original_content'][:100]}...")
                else:
                    print(f"      📄 {doc_data['original_content']}")
                print()

        except KeyboardInterrupt:
            print("\n\n👋 Exiting demo...")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def main():
    """Main execution"""
    print_banner()

    if not setup_environment():
        return

    try:
        rag_pipeline = initialize_system()
        if rag_pipeline is None:
            return

        # Run interactive demo
        run_demo(rag_pipeline)

        print(f"\n🎉 Demo completed at: {datetime.now().strftime('%H:%M:%S')}")

    except Exception as e:
        print(f"❌ System error: {e}")
        print("💡 This might be due to:")
        print("   - Model download issues (check internet connection)")
        print("   - Insufficient memory (try reducing MAX_DOCUMENTS)")
        print("   - Model compatibility issues")

if __name__ == "__main__":
    main()
