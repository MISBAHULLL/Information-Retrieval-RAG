# -*- coding: utf-8 -*-
"""
=============================================================================
INDEXER.PY - Pembuatan Index FAISS dan BM25
=============================================================================

File ini bertanggung jawab untuk membuat dan mengelola index pencarian.

DUA JENIS INDEX:
================
1. FAISS Index (Semantic Search)
   - Menyimpan vektorembedding setiap dokumen
   - Mencari berdasarkan kemiripan vektor (cosine similarity)
   - Cepat untuk dataset besar
   
2. BM25 Index (Keyword Search)
   - Menyimpan statistik kata (term frequency, document frequency)
   - Mencari berdasarkan kecocokan kata kunci
   - Efektif untuk exact matching

FILE YANG DIHASILKAN:
=====================
- index.faiss      → FAISS index binary
- documents.pkl    → Metadata semua dokumen
- bm25_data.pkl    → BM25 index dan tokenized corpus

=============================================================================
"""

import faiss  # Facebook AI Similarity Search
import pickle  # Untuk serialisasi object Python
import numpy as np  # Operasi array/matriks
from typing import List, Dict, Any  # Type hints
import os  # Operasi file system
import logging  # Logging untuk debugging
from tqdm import tqdm  # Progress bar
from rank_bm25 import BM25Okapi  # Algorithm BM25
from nltk.tokenize import word_tokenize  # Tokenisasi kata

# Setup logger
logger = logging.getLogger(__name__)


class FAISSIndexer:
    """
    ==========================================================================
    CLASS: FAISSIndexer
    ==========================================================================
    
    Class untuk membangun dan mengelola FAISS + BM25 index.
    
    FAISS (Facebook AI Similarity Search):
    - Library untuk similarity search yang sangat cepat
    - Mendukung miliaran vektor dengan response time ms
    - Kita pakai IndexFlatIP (Inner Product) untuk cosine similarity
    
    Contoh penggunaan:
        indexer = FAISSIndexer("sentence-transformers/all-MiniLM-L6-v2")
        indexer.build_index(documents, "data/processed/faiss_index")
    """
    
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        """
        Inisialisasi FAISSIndexer dengan embedding model.
        
        Parameters:
        -----------
        model_name : str
            Nama model SentenceTransformer untuk generate embeddings.
            Model ini akan mengubah teks → vektor 384 dimensi.
        """
        try:
            # Import embedder dari file terpisah
            from .embedder import SentenceTransformerEmbedder
            
            # Inisialisasi embedder untuk mengubah teks → vektor
            self.embedder = SentenceTransformerEmbedder(model_name)
            
            # Placeholder untuk FAISS index
            self.index = None
            
            # List untuk menyimpan metadata dokumen
            self.documents = []
            
            # Placeholder untuk BM25 index
            self.bm25 = None
            
            # Corpus yang sudah di-tokenize untuk BM25
            self.tokenized_corpus = []
            
            logger.info(f"Initialized FAISS indexer with model: {model_name}")
            
        except Exception as e:
            logger.error(f"Error initializing embedder: {e}")
            raise

    def build_index(self, documents: List[Dict[str, Any]], save_dir: str):
        """
        =======================================================================
        METHOD UTAMA: Build FAISS + BM25 index dari dokumen
        =======================================================================
        
        Proses:
        1. Extract teks dari dokumen
        2. Generate embeddings dengan SentenceTransformer
        3. Normalize embeddings untuk cosine similarity
        4. Buat FAISS index (IndexFlatIP)
        5. Build BM25 index
        6. Simpan semua index ke disk
        
        Parameters:
        -----------
        documents : List[Dict]
            List dokumen yang sudah diproses
            Harus memiliki key 'processed_content'
            
        save_dir : str
            Folder untuk menyimpan index
        """
        # Validasi input
        if not documents:
            logger.error("No documents provided for indexing")
            return

        logger.info(f"Building index with {len(documents)} documents...")

        try:
            # =================================================================
            # STEP 1: Extract teks untuk embedding
            # =================================================================
            # Ambil processed_content dari setiap dokumen
            texts = [doc['processed_content'] for doc in documents]

            # =================================================================
            # STEP 2: Generate embeddings
            # =================================================================
            logger.info("Generating embeddings...")
            # embed_documents() akan mengubah list teks → matrix embeddings
            # Shape: (num_docs, embedding_dim) misal (300, 384)
            embeddings = self.embedder.embed_documents(texts)

            # Validasi hasil embedding
            if embeddings.size == 0:
                logger.error("No embeddings generated")
                return

            # =================================================================
            # STEP 3: Normalize embeddings
            # =================================================================
            # Normalisasi L2 diperlukan untuk cosine similarity
            # Setelah normalisasi, dot product = cosine similarity
            faiss.normalize_L2(embeddings)

            # =================================================================
            # STEP 4: Buat FAISS index
            # =================================================================
            # IndexFlatIP = Flat (brute force) + Inner Product
            # IP (Inner Product) dengan normalized vectors = Cosine Similarity
            dimension = embeddings.shape[1]  # Dimensi embedding (384)
            self.index = faiss.IndexFlatIP(dimension)
            
            # Tambahkan embeddings ke index
            # FAISS membutuhkan float32
            self.index.add(embeddings.astype('float32'))

            # Simpan referensi dokumen
            self.documents = documents

            # =================================================================
            # STEP 5: Build BM25 index
            # =================================================================
            logger.info("Building BM25 index...")
            self.tokenized_corpus = []
            
            for doc in documents:
                text = doc.get('processed_content', '')
                try:
                    # Tokenize dengan NLTK
                    tokens = word_tokenize(text.lower())
                    # Filter token pendek
                    tokens = [t for t in tokens if len(t) > 1]
                except:
                    # Fallback ke simple split
                    tokens = text.lower().split()
                self.tokenized_corpus.append(tokens)
            
            # Buat BM25Okapi index
            self.bm25 = BM25Okapi(self.tokenized_corpus)
            logger.info(f"BM25 index built with {len(self.tokenized_corpus)} documents")

            # =================================================================
            # STEP 6: Simpan ke disk
            # =================================================================
            # Buat folder jika belum ada
            os.makedirs(save_dir, exist_ok=True)
            
            # Simpan FAISS index
            faiss.write_index(self.index, os.path.join(save_dir, 'index.faiss'))

            # Simpan dokumen (pickle format)
            with open(os.path.join(save_dir, 'documents.pkl'), 'wb') as f:
                pickle.dump(documents, f)
            
            # Simpan BM25 data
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
        """
        Load FAISS + BM25 index yang sudah ada dari disk.
        
        Parameters:
        -----------
        save_dir : str
            Folder yang berisi index files
            
        Returns:
        --------
        bool
            True jika berhasil load, False jika gagal
        """
        try:
            # Path ke masing-masing file
            index_path = os.path.join(save_dir, 'index.faiss')
            documents_path = os.path.join(save_dir, 'documents.pkl')

            # Cek apakah file ada
            if not os.path.exists(index_path) or not os.path.exists(documents_path):
                logger.error(f"Index files not found in {save_dir}")
                return False

            # Load FAISS index
            self.index = faiss.read_index(index_path)

            # Load dokumen
            with open(documents_path, 'rb') as f:
                self.documents = pickle.load(f)
            
            # Load BM25 data jika ada
            bm25_path = os.path.join(save_dir, 'bm25_data.pkl')
            if os.path.exists(bm25_path):
                with open(bm25_path, 'rb') as f:
                    bm25_data = pickle.load(f)
                    self.bm25 = bm25_data['bm25']
                    self.tokenized_corpus = bm25_data['tokenized_corpus']
                logger.info(f"BM25 index loaded successfully")
            else:
                # Jika BM25 tidak ada, hybrid search akan rebuild
                logger.warning("BM25 index not found, hybrid search will rebuild it")
                self.bm25 = None
                self.tokenized_corpus = []

            logger.info(f"Index loaded successfully with {len(self.documents)} documents")
            return True

        except Exception as e:
            logger.error(f"Error loading index: {e}")
            return False
