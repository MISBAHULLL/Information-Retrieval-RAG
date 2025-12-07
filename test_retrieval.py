#!/usr/bin/env python3
"""Test retrieval system"""

import sys
sys.path.append('src')

from src.config import Config
from src.indexer import FAISSIndexer
from src.retriever import DocumentRetriever
import pickle

config = Config()

print("Testing Retrieval System")
print("=" * 50)

# Load articles
print("\n[1] Loading articles...")
with open(config.PROCESSED_PATH, 'rb') as f:
    articles = pickle.load(f)
print(f"Loaded {len(articles)} articles")

# Load indexer
print("\n[2] Loading indexer...")
indexer = FAISSIndexer(model_name=config.EMBEDDING_MODEL)
indexer.load_index(config.INDEX_PATH)
print("Indexer loaded")

# Create retriever
print("\n[3] Creating retriever...")
retriever = DocumentRetriever(indexer)
print("Retriever ready")

# Test query
print("\n[4] Testing retrieval...")
test_query = "What is the latest technology news?"
print(f"Query: {test_query}")

try:
    results = retriever.retrieve(test_query, k=3)
    print(f"\nFound {len(results)} results:")
    
    for i, result in enumerate(results, 1):
        doc = result['document']
        print(f"\n[{i}] Score: {result['score']:.4f}")
        print(f"    Category: {doc['category']}")
        print(f"    Headline: {doc['original_headline'][:80]}")
        
except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
