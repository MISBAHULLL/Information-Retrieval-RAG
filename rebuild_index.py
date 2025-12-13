#!/usr/bin/env python3
"""Rebuild FAISS index"""

import sys
import pickle
import shutil
import os

sys.path.append('src')

from src.config import Config
from src.indexer import FAISSIndexer

config = Config()

print("Rebuilding FAISS + BM25 Index")
print("=" * 50)

# Load articles
print("\n[1] Loading articles...")
with open(config.PROCESSED_PATH, 'rb') as f:
    articles = pickle.load(f)
print(f"Loaded {len(articles)} articles")

# Backup old index
if os.path.exists(config.INDEX_PATH):
    print("\n[2] Backing up old index...")
    backup_path = config.INDEX_PATH + "_backup"
    if os.path.exists(backup_path):
        shutil.rmtree(backup_path)
    shutil.copytree(config.INDEX_PATH, backup_path)
    print(f"Backed up to: {backup_path}")
    
    # Remove old index
    shutil.rmtree(config.INDEX_PATH)
    print("Old index removed")

# Build new index
print("\n[3] Building new index...")
indexer = FAISSIndexer(model_name=config.EMBEDDING_MODEL)
indexer.build_index(articles, config.INDEX_PATH)

print("\n" + "=" * 50)
print("[SUCCESS] Index rebuilt successfully!")
print("You can now run main.py")
