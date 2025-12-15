# 🔍 RAG News System - Sistem Tanya Jawab Berita

Sistem Retrieval-Augmented Generation (RAG) untuk menjawab pertanyaan berdasarkan dataset berita HuffPost menggunakan FAISS, BM25, dan Flan-T5.

---

## 📋 Daftar Isi

- [Gambaran Umum](#-gambaran-umum)
- [Fitur Sistem](#-fitur-sistem)
- [Arsitektur](#-arsitektur)
- [Struktur Proyek](#-struktur-proyek)
- [Penjelasan Setiap File](#-penjelasan-setiap-file)
- [Instalasi](#-instalasi)
- [Cara Menjalankan](#-cara-menjalankan)
- [Konfigurasi](#-konfigurasi)
- [Contoh Penggunaan](#-contoh-penggunaan)

---

## 🎯 Gambaran Umum

### Apa itu RAG (Retrieval-Augmented Generation)?

RAG adalah teknik yang menggabungkan:
1. **Retrieval (Pengambilan)**: Mencari dokumen relevan dari database
2. **Generation (Generasi)**: Menghasilkan jawaban berdasarkan dokumen yang ditemukan

### Mengapa RAG Penting?

- ✅ **Mengurangi Halusinasi**: LLM hanya menjawab berdasarkan dokumen yang ada
- ✅ **Pengetahuan Terkini**: Bisa menggunakan data terbaru tanpa melatih ulang model
- ✅ **Dapat Diverifikasi**: Jawaban bisa dilacak ke sumber dokumen

---

## ✨ Fitur Sistem

| Fitur | Deskripsi |
|-------|-----------|
| **Hybrid Search** | Kombinasi FAISS (semantic) + BM25 (keyword) untuk retrieval akurat |
| **Re-ranking** | Cross-Encoder untuk menyaring dokumen paling relevan |
| **Anti-Halusinasi** | Prompt terstruktur dan validasi jawaban |
| **Model Lokal** | Flan-T5-small berjalan offline tanpa API |
| **FAISS Indexing** | Pencarian vektor cepat untuk dokumen besar |

---

## 🏗️ Arsitektur

```
┌─────────────────────────────────────────────────────────────────────┐
│                    ALUR KERJA RAG SYSTEM                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   [1] USER QUERY                                                    │
│         │                                                            │
│         ▼                                                            │
│   [2] HYBRID RETRIEVAL                                              │
│         ├──────────────────┬────────────────┐                       │
│         ▼                  ▼                │                       │
│   ┌──────────┐       ┌──────────┐          │                       │
│   │  FAISS   │       │   BM25   │          │                       │
│   │(Semantic)│       │(Keyword) │          │                       │
│   └────┬─────┘       └────┬─────┘          │                       │
│        │                  │                │                       │
│        └────────┬─────────┘                │                       │
│                 ▼                          │                       │
│        [3] RRF FUSION                      │                       │
│                 │                          │                       │
│                 ▼                          │                       │
│        [4] CROSS-ENCODER RE-RANKING        │                       │
│                 │                          │                       │
│                 ▼                          │                       │
│        [5] TOP-K DOCUMENTS                 │                       │
│                 │                          │                       │
│                 ▼                          │                       │
│        [6] PROMPT CONSTRUCTION             │                       │
│                 │                          │                       │
│                 ▼                          │                       │
│        [7] FLAN-T5 GENERATION              │                       │
│                 │                          │                       │
│                 ▼                          │                       │
│        [8] ANSWER OUTPUT                   │                       │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Penjelasan Setiap Tahap:

| Tahap | Komponen | Fungsi |
|-------|----------|--------|
| 1 | User Query | Pertanyaan dari pengguna |
| 2 | Hybrid Retrieval | Mencari dokumen dengan 2 metode |
| 3 | RRF Fusion | Menggabungkan hasil FAISS dan BM25 |
| 4 | Re-ranking | Menyaring dokumen terbaik dengan Cross-Encoder |
| 5 | Top-K Documents | Mengambil K dokumen teratas |
| 6 | Prompt Construction | Menyusun prompt dengan konteks |
| 7 | Flan-T5 Generation | Menghasilkan jawaban |
| 8 | Answer Output | Jawaban final untuk pengguna |

---

## 📁 Struktur Proyek

```
EAS_RAG - New Models/
│
├── 📂 data/
│   ├── 📂 raw/
│   │   └── News_Category_Dataset_v3.json    # Dataset berita HuffPost
│   └── 📂 processed/
│       ├── processed_articles.pkl           # Artikel yang sudah diproses
│       └── 📂 faiss_index/
│           ├── index.faiss                  # Index FAISS
│           ├── documents.pkl                # Metadata dokumen
│           └── bm25_data.pkl                # Index BM25
│
├── 📂 models/
│   └── 📂 flan-t5-small/                    # Model LLM lokal
│       ├── pytorch_model.bin                # Weights model
│       ├── tokenizer.json                   # Tokenizer
│       └── config.json                      # Konfigurasi model
│
├── 📂 src/                                  # Source code utama
│   ├── config.py                            # Konfigurasi sistem
│   ├── preprocessor.py                      # Preprocessing teks
│   ├── embedder.py                          # Embedding generator
│   ├── indexer.py                           # FAISS + BM25 indexing
│   ├── retriever.py                         # FAISS-only retriever
│   ├── hybrid_retriever.py                  # Hybrid retriever
│   ├── reranker.py                          # Cross-Encoder re-ranker
│   ├── llm.py                               # Generator (Flan-T5)
│   ├── rag_pipeline.py                      # Orchestrator utama
│   └── evaluator.py                         # Evaluasi sistem
│
├── main.py                                  # Entry point utama
├── rebuild_index.py                         # Script rebuild index
├── requirements.txt                         # Dependencies
└── README.md                                # Dokumentasi ini
```

---

## 📖 Penjelasan Setiap File

### 📂 src/config.py
**Fungsi**: Menyimpan semua pengaturan sistem dalam satu tempat.

```python
# Contoh isi:
DATA_PATH = "data/raw/..."           # Lokasi dataset
EMBEDDING_MODEL = "all-MiniLM..."    # Model embedding
USE_HYBRID_SEARCH = True             # Aktifkan hybrid search
USE_RERANKER = True                  # Aktifkan re-ranking
TOP_K = 3                            # Jumlah dokumen diambil
```

---

### 📂 src/preprocessor.py
**Fungsi**: Membersihkan dan memproses teks mentah menjadi format yang siap di-index.

**Proses yang dilakukan**:
1. Menghapus URL dan HTML tags
2. Tokenisasi (memecah kalimat jadi kata-kata)
3. Lemmatization (mengubah kata ke bentuk dasar)
4. Menghapus stopwords (kata-kata umum seperti "the", "is", "a")

---

### 📂 src/embedder.py
**Fungsi**: Mengubah teks menjadi vektor numerik (embeddings) menggunakan SentenceTransformer.

**Model yang digunakan**: `all-MiniLM-L6-v2`
- Output: Vektor 384 dimensi untuk setiap teks
- Kegunaan: Mencari dokumen yang mirip secara makna

---

### 📂 src/indexer.py
**Fungsi**: Membangun index untuk pencarian cepat.

**Dua jenis index yang dibuat**:
1. **FAISS Index**: Untuk semantic search (pencarian berdasarkan makna)
2. **BM25 Index**: Untuk keyword search (pencarian berdasarkan kata kunci)

---

### 📂 src/hybrid_retriever.py
**Fungsi**: Menggabungkan hasil FAISS dan BM25 untuk retrieval yang lebih akurat.

**Metode penggabungan**: Reciprocal Rank Fusion (RRF)
```
RRF_score = Σ 1/(k + rank)
```
Dokumen yang muncul di kedua hasil akan mendapat skor lebih tinggi.

---

### 📂 src/reranker.py
**Fungsi**: Menyaring ulang dokumen dengan Cross-Encoder untuk presisi tinggi.

**Cara kerja**:
1. Retrieve 10 kandidat dokumen
2. Cross-Encoder menilai setiap pasangan (query, dokumen)
3. Ambil 3 dokumen dengan skor tertinggi

---

### 📂 src/llm.py
**Fungsi**: Menghasilkan jawaban menggunakan model Flan-T5-Small.

**Fitur anti-halusinasi**:
- Prompt terstruktur dengan rules
- Deteksi pola jawaban tidak valid
- Grounded generation (hanya berdasarkan konteks)

---

### 📂 src/rag_pipeline.py
**Fungsi**: Mengorkestrasikan seluruh alur RAG dari pertanyaan hingga jawaban.

**Alur dalam pipeline**:
1. Terima pertanyaan → 2. Retrieve dokumen → 3. Re-rank → 4. Generate jawaban

---

### 📂 main.py
**Fungsi**: Entry point untuk menjalankan sistem RAG.

**Yang dilakukan saat startup**:
1. Load dataset dan index
2. Inisialisasi retriever, reranker, dan LLM
3. Mulai loop interaktif untuk tanya jawab

---

## 🚀 Instalasi

### Prasyarat
- Python 3.11+
- 8GB RAM (minimum), 16GB disarankan
- 2GB ruang disk

### Langkah Instalasi

```bash
# 1. Clone repository
git clone <repository-url>
cd "EAS_RAG - New Models"

# 2. Buat virtual environment
python -m venv venv

# 3. Aktifkan virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Download dataset
# Letakkan News_Category_Dataset_v3.json di data/raw/

# 6. Download model Flan-T5-Small
# Letakkan di folder models/flan-t5-small/
```

---

## ▶️ Cara Menjalankan

### Langkah 1: Build Index (Pertama Kali)

```bash
python rebuild_index.py
```

**Output yang diharapkan**:
```
Rebuilding FAISS + BM25 Index
==================================================
[1] Loading articles...
Loaded 300 articles
[2] Backing up old index...
[3] Building new index...
Building BM25 index...
BM25 index built with 300 documents
[SUCCESS] Index rebuilt successfully!
```

### Langkah 2: Jalankan Sistem

```bash
python main.py
```

**Output yang diharapkan**:
```
RAG News System - Final Project
==================================================
Embedding: sentence-transformers/all-MiniLM-L6-v2
Generator: models/flan-t5-small
Hybrid Search: Enabled (FAISS + BM25)
Re-ranking: Enabled (Cross-Encoder)
Started: 2024-12-13 15:00:00

[INIT] INITIALIZING SYSTEM COMPONENTS...
[1/3] Preprocessing data...
   [OK] Loaded 300 preprocessed articles
[2/3] Building search index...
   [OK] FAISS index loaded successfully
[3/3] Loading language models...
   Using Hybrid Retriever (FAISS + BM25)...
   Loading Cross-Encoder Re-ranker...

[SUCCESS] System initialization completed!

==================================================
RAG System Ready! Ask your questions.
Type 'exit' or 'quit' to stop.
==================================================

Your question: _
```

---

## ⚙️ Konfigurasi

Edit file `src/config.py` untuk mengubah pengaturan:

```python
class Config:
    # === DATA PATHS ===
    DATA_PATH = "data/raw/News_Category_Dataset_v3.json"
    
    # === MODEL SETTINGS ===
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    LLM_MODEL = "models/flan-t5-small"
    
    # === PROCESSING ===
    MAX_DOCUMENTS = 300   # Jumlah dokumen yang diproses
    
    # === RETRIEVAL ===
    TOP_K = 3             # Jumlah dokumen hasil akhir
    USE_HYBRID_SEARCH = True   # Aktifkan hybrid search
    USE_RERANKER = True        # Aktifkan re-ranking
    RERANK_TOP_K = 10          # Kandidat sebelum re-ranking
```

---

## 💬 Contoh Penggunaan

### Pertanyaan tentang Teknologi
```
Your question: What are the latest technology news?
```

### Pertanyaan tentang Politik
```
Your question: What happened in politics?
```

### Pertanyaan Spesifik
```
Your question: Tell me about Tesla
```

### Keluar dari Sistem
```
Your question: exit
```

---

## 🔧 Troubleshooting

| Masalah | Solusi |
|---------|--------|
| `ModuleNotFoundError: rank_bm25` | Jalankan: `pip install rank-bm25` |
| `FAISS dimension mismatch` | Jalankan: `python rebuild_index.py` |
| Model loading stuck | Periksa folder `models/flan-t5-small/` lengkap |
| Out of memory | Kurangi `MAX_DOCUMENTS` di config.py |

---

## 📚 Referensi

- [HuffPost News Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset)
- [FAISS by Facebook AI](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)
- [Flan-T5 by Google](https://huggingface.co/google/flan-t5-small)

---

## 👨‍💻 Dikembangkan Untuk

Tugas Akhir Mata Kuliah **Information Retrieval**
Semester 5

---

*Dokumentasi terakhir diperbarui: Desember 2024*
