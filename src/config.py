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
    MAX_DOCUMENTS = 300  # Kita kurangi agar lebih cepat
    CHUNK_SIZE = 100

    # Retrieval settings
    TOP_K = 3

    # Generation settings
    MAX_LENGTH = 200
    TEMPERATURE = 0.7

config = Config()
