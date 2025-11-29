import os

class Config:
    # Paths
    DATA_PATH = "data/raw/News_Category_Dataset_v3.json"
    PROCESSED_PATH = "data/processed/processed_articles.pkl"
    INDEX_PATH = "data/processed/faiss_index"

    # Model settings
    EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
    LLM_MODEL = "google/flan-t5-base"

    # Preprocessing settings
    PRESERVE_NUMBERS = True
    MIN_TOKEN_LENGTH = 2
    MAX_DOCUMENTS = 3000

    # Retrieval settings
    TOP_K = 3

    # Generation settings
    MAX_LENGTH = 300
    TEMPERATURE = 0.3
    DO_SAMPLE = False

config = Config()
