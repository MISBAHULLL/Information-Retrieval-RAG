# -*- coding: utf-8 -*-
"""Indexer - Pembuatan Index FAISS dan BM25."""

import faiss
import pickle
import numpy as np
from typing import List, Dict, Any
import os
import logging
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)


class FAISSIndexer:
    """Class untuk membangun dan mengelola FAISS + BM25 index."""
    
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        """Inisialisasi FAISSIndexer dengan embedding model."""
        try:
            from .embedder import SentenceTransformerEmbedder
            self.embedder = SentenceTransformerEmbedder(model_name)
            self.index = None
            self.documents = []
            self.bm25 = None
            self.tokenized_corpus = []
            logger.info(f"Initialized FAISS indexer with model: {model_name}")
        except Exception as e:
            logger.error(f"Error initializing embedder: {e}")
            raise

    def build_index(self, documents: List[Dict[str, Any]], save_dir: str):
        """Build FAISS + BM25 index dari dokumen."""
        if not documents:
            logger.error("No documents provided for indexing")
            return

        logger.info(f"Building index with {len(documents)} documents...")

        try:
            texts = [doc['processed_content'] for doc in documents]

            logger.info("Generating embeddings...")
            embeddings = self.embedder.embed_documents(texts)

            if embeddings.size == 0:
                logger.error("No embeddings generated")
                return

            faiss.normalize_L2(embeddings)

            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)
            self.index.add(embeddings.astype('float32'))
            self.documents = documents

            logger.info("Building BM25 index...")
            self.tokenized_corpus = []
            
            for doc in documents:
                text = doc.get('processed_content', '')
                try:
                    tokens = word_tokenize(text.lower())
                    tokens = [t for t in tokens if len(t) > 1]
                except:
                    tokens = text.lower().split()
                self.tokenized_corpus.append(tokens)
            
            self.bm25 = BM25Okapi(self.tokenized_corpus)
            logger.info(f"BM25 index built with {len(self.tokenized_corpus)} documents")

            os.makedirs(save_dir, exist_ok=True)
            faiss.write_index(self.index, os.path.join(save_dir, 'index.faiss'))

            with open(os.path.join(save_dir, 'documents.pkl'), 'wb') as f:
                pickle.dump(documents, f)
            
            with open(os.path.join(save_dir, 'bm25_data.pkl'), 'wb') as f:
                pickle.dump({
                    'bm25': self.bm25,
                    'tokenized_corpus': self.tokenized_corpus
                }, f)

            logger.info(f"Index built successfully with {len(documents)} documents")
            logger.info(f"FAISS + BM25 index saved to {save_dir}")

        except Exception as e:
            logger.error(f"Error building index: {e}")
            raise

    def load_index(self, save_dir: str):
        """Load FAISS + BM25 index yang sudah ada dari disk."""
        try:
            index_path = os.path.join(save_dir, 'index.faiss')
            documents_path = os.path.join(save_dir, 'documents.pkl')

            if not os.path.exists(index_path) or not os.path.exists(documents_path):
                logger.error(f"Index files not found in {save_dir}")
                return False

            self.index = faiss.read_index(index_path)

            with open(documents_path, 'rb') as f:
                self.documents = pickle.load(f)
            
            bm25_path = os.path.join(save_dir, 'bm25_data.pkl')
            if os.path.exists(bm25_path):
                with open(bm25_path, 'rb') as f:
                    bm25_data = pickle.load(f)
                    self.bm25 = bm25_data['bm25']
                    self.tokenized_corpus = bm25_data['tokenized_corpus']
                logger.info(f"BM25 index loaded successfully")
            else:
                logger.warning("BM25 index not found, hybrid search will rebuild it")
                self.bm25 = None
                self.tokenized_corpus = []

            logger.info(f"Index loaded successfully with {len(self.documents)} documents")
            return True

        except Exception as e:
            logger.error(f"Error loading index: {e}")
            return False
