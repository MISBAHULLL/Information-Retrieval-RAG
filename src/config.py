import os

class Config:
    # Paths
    DATA_PATH = "data/raw/News_Category_Dataset_v3.json"
    PROCESSED_PATH = "data/processed/processed_articles.pkl"
    INDEX_PATH = "data/processed/faiss_index"

    # Model settings
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL = "models/flan-t5-small"


    # Processing settings
    MAX_DOCUMENTS = 300  # panjang kalimat yang di process
    CHUNK_SIZE = 100     # panjang potongan teks atau token per document

    # Retrieval settings
    TOP_K = 3            # jumlah dokumen teratas yang diambil dari FAISS untuk menjawab pertanyaan.
    
    # Hybrid Search settings
    USE_HYBRID_SEARCH = True   # Aktifkan hybrid search (FAISS + BM25)
    BM25_WEIGHT = 0.5          # Bobot untuk BM25 keyword search
    FAISS_WEIGHT = 0.5         # Bobot untuk FAISS semantic search
    RRF_K = 60                 # Konstanta untuk Reciprocal Rank Fusion
    # Generation settings
    MAX_LENGTH = 200    # Panjang maksimum jawaban LLM (dalam token).
    TEMPERATURE = 0.7   # Mengatur kreativitas jawaban.

config = Config()
