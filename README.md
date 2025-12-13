# RAG News System - Information Retrieval Final Project

A Retrieval-Augmented Generation (RAG) system for news article question answering using FAISS indexing and Flan-T5 language model.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

## 🎯 Overview

This system implements a complete RAG pipeline that:
1. Preprocesses news articles from HuffPost dataset
2. Creates semantic embeddings using SentenceTransformers
3. Indexes documents using FAISS for fast similarity search
4. Retrieves relevant documents based on user queries
5. Generates natural language answers using Flan-T5-Small model

## ✨ Features

- **Efficient Document Retrieval**: FAISS-based vector search for fast document retrieval
- **Semantic Search**: Uses sentence-transformers for meaningful embeddings
- **Natural Language Generation**: Flan-T5-Small for coherent answer generation
- **Text Preprocessing**: NLTK-based cleaning, tokenization, and lemmatization
- **Interactive CLI**: User-friendly command-line interface
- **Configurable**: Easy configuration through `config.py`
- **Error Handling**: Robust error handling with fallback mechanisms

## 🏗️ System Architecture

```
User Query
    ↓
[Text Preprocessing]
    ↓
[Embedding Generation] (SentenceTransformer)
    ↓
[FAISS Vector Search]
    ↓
[Top-K Document Retrieval]
    ↓
[Context Building]
    ↓
[Flan-T5 Answer Generation]
    ↓
Answer Output
```

### Components:

1. **Preprocessor** (`src/preprocessor.py`)
   - Loads and cleans news articles
   - Tokenization and lemmatization
   - Removes stopwords and special characters

2. **Embedder** (`src/embedder.py`)
   - Converts text to dense vectors
   - Uses `sentence-transformers/all-MiniLM-L6-v2`
   - 384-dimensional embeddings

3. **Indexer** (`src/indexer.py`)
   - Builds FAISS index for fast similarity search
   - Uses IndexFlatIP (Inner Product) for cosine similarity
   - Stores document metadata

4. **Retriever** (`src/retriever.py`)
   - Searches FAISS index with query embeddings
   - Returns top-K most relevant documents
   - Includes relevance scores

5. **LLM** (`src/llm.py`)
   - Flan-T5-Small for answer generation
   - Context-aware prompting
   - Hallucination detection and filtering

6. **RAG Pipeline** (`src/rag_pipeline.py`)
   - Orchestrates the entire workflow
   - Handles timeouts and errors
   - Memory management

## 📦 Requirements

### System Requirements
- Python 3.11+
- Windows/Linux/macOS
- 8GB RAM minimum (16GB recommended)
- 2GB free disk space

### Python Dependencies
```
faiss-cpu==1.7.4
transformers==4.35.2
torch==2.1.2
sentence-transformers==2.2.2
nltk==3.8.1
numpy==1.24.3
pandas==2.1.3
tqdm==4.66.1
huggingface-hub==0.19.4
```

## 🚀 Installation

### 1. Clone Repository
```bash
git clone <repository-url>
cd "EAS_RAG - New Models"
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Dataset
Place `News_Category_Dataset_v3.json` in `data/raw/` directory.

Dataset source: [HuffPost News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset)

### 5. Download Flan-T5-Small Model
Download the model and place it in `models/flan-t5-small/`:

```bash
# Using git-lfs
git lfs install
git clone https://huggingface.co/google/flan-t5-small models/flan-t5-small
```

Or download manually from: https://huggingface.co/google/flan-t5-small

Required files:
- `config.json`
- `generation_config.json`
- `pytorch_model.bin`
- `tokenizer.json`
- `tokenizer_config.json`
- `special_tokens_map.json`
- `spiece.model`

### 6. First Run Setup
```bash
python main.py
```

On first run, the system will:
- Download NLTK resources
- Process the dataset
- Build FAISS index
- Load models

This may take 5-10 minutes.

## 💻 Usage

### Basic Usage
```bash
python main.py
```

### Example Queries
```
Your question: What are the latest technology news?
Your question: Tell me about climate change
Your question: What happened in politics?
Your question: Give me business updates
```

### Exit
Type `exit`, `quit`, or `q` to stop the program.

## 📁 Project Structure

```
EAS_RAG - New Models/
├── data/
│   ├── raw/
│   │   └── News_Category_Dataset_v3.json
│   └── processed/
│       ├── processed_articles.pkl
│       └── faiss_index/
│           ├── index.faiss
│           └── documents.pkl
├── models/
│   └── flan-t5-small/
│       ├── config.json
│       ├── pytorch_model.bin
│       └── ...
├── src/
│   ├── config.py              # Configuration settings
│   ├── preprocessor.py        # Text preprocessing
│   ├── embedder.py            # Embedding generation
│   ├── indexer.py             # FAISS indexing
│   ├── retriever.py           # Document retrieval
│   ├── llm.py                 # Language model
│   └── rag_pipeline.py        # Main pipeline
├── main.py                    # Entry point
├── requirements.txt           # Dependencies
├── rebuild_index.py           # Rebuild FAISS index
├── test_retrieval.py          # Test retrieval system
├── test_local_model.py        # Test model loading
└── README.md                  # This file
```

## ⚙️ Configuration

Edit `src/config.py` to customize:

```python
class Config:
    # Paths
    DATA_PATH = "data/raw/News_Category_Dataset_v3.json"
    PROCESSED_PATH = "data/processed/processed_articles.pkl"
    INDEX_PATH = "data/processed/faiss_index"

    # Model settings
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL = "models/flan-t5-small"

    # Processing settings
    MAX_DOCUMENTS = 300  # Number of articles to process
    CHUNK_SIZE = 100

    # Retrieval settings
    TOP_K = 3  # Number of documents to retrieve

    # Generation settings
    MAX_LENGTH = 200
    TEMPERATURE = 0.7
```

## 🔧 Troubleshooting

### Issue: "Module not found" errors
**Solution:**
```bash
pip install -r requirements.txt --force-reinstall
```

### Issue: FAISS dimension mismatch
**Solution:**
```bash
python rebuild_index.py
```

### Issue: Model loading stuck
**Solution:**
- Check if model files are complete in `models/flan-t5-small/`
- Run `python test_local_model.py` to diagnose

### Issue: "DLL initialization failed" (Windows)
**Solution:**
```bash
pip uninstall torch torchvision -y
pip install torch==2.1.2 torchvision==0.16.2 --no-cache-dir
```

### Issue: Out of memory
**Solution:**
- Reduce `MAX_DOCUMENTS` in `config.py`
- Reduce `TOP_K` to 2 or 1
- Close other applications

### Issue: Slow performance
**Solution:**
- Use GPU if available (install `torch` with CUDA)
- Reduce `MAX_DOCUMENTS`
- Reduce `num_beams` in `llm.py`

### Issue: Poor answer quality
**Solution:**
- Increase `TOP_K` to retrieve more documents
- Adjust prompt in `llm.py` → `_build_flan_t5_prompt()`
- Use larger model (e.g., `flan-t5-base`)

## 🧪 Testing

### Test Retrieval System
```bash
python test_retrieval.py
```

### Test Model Loading
```bash
python test_local_model.py
```

### Rebuild Index
```bash
python rebuild_index.py
```

## 📊 Performance Metrics

- **Indexing Speed**: ~100 documents/second
- **Retrieval Speed**: <0.5 seconds for top-3 documents
- **Generation Speed**: 0.5-2 seconds per answer (CPU)
- **Memory Usage**: ~2-4GB RAM

## 🎓 Academic Context

This project was developed as a final project for Information Retrieval course, demonstrating:
- Vector-based document retrieval
- Semantic search techniques
- RAG architecture implementation
- NLP preprocessing pipelines
- Evaluation of retrieval systems

## 📝 License

This project is for educational purposes.

## 👥 Contributors

- [Your Name] - Developer

## 🙏 Acknowledgments

- HuffPost for the news dataset
- Hugging Face for transformers and models
- Facebook AI for FAISS
- Sentence-Transformers team

## 📧 Contact

For questions or issues, please open an issue in the repository.

---

**Note**: This system is designed for educational purposes and may not be suitable for production use without further optimization and testing.
