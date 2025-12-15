# -*- coding: utf-8 -*-
"""
=============================================================================
LLM.PY - Generator Jawaban dengan Flan-T5
=============================================================================

File ini mengimplementasikan komponen Generator dalam arsitektur RAG.
Tugasnya: menerima konteks (dokumen relevan) dan pertanyaan, lalu 
menghasilkan jawaban dalam bahasa natural.

MODEL YANG DIGUNAKAN:
====================
Flan-T5-Small (~77M parameter)
- Model sequence-to-sequence dari Google
- Sudah di-finetune pada berbagai task termasuk QA
- Berjalan lokal tanpa perlu API
- Ukuran kecil (~300MB), cocok untuk laptop

ANTI-HALUSINASI:
================
1. Grounded Prompting - instruksi untuk hanya gunakan konteks
2. Deterministic Generation - do_sample=False
3. Pattern Detection - deteksi jawaban tidak valid
4. Structured Prompt - format yang jelas untuk model

=============================================================================
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM  # Library HuggingFace
import torch  # PyTorch untuk deep learning
from typing import List, Dict, Any  # Type hints
import logging  # Untuk logging
import sys  # Akses system
import os  # Operasi file system

# Setup logger
logger = logging.getLogger(__name__)

# Disable warning tentang symlinks (Windows)
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'


class FlanT5SmallLLM:
    """
    ==========================================================================
    CLASS: FlanT5SmallLLM
    ==========================================================================
    
    Generator jawaban menggunakan model Flan-T5-Small.
    
    Flan-T5 adalah versi T5 yang sudah di-finetune (instruction tuned)
    sehingga lebih baik dalam mengikuti instruksi.
    
    Contoh penggunaan:
        llm = FlanT5SmallLLM("models/flan-t5-small")
        answer = llm.generate_answer("What is Tesla?", context_docs)
    """
    
    def __init__(self, model_name="models/flan-t5-small"):
        """
        Inisialisasi Flan-T5 model dari folder lokal.
        
        Parameters:
        -----------
        model_name : str
            Path ke folder model lokal yang berisi:
            - pytorch_model.bin (weights)
            - tokenizer.json (tokenizer)
            - config.json (konfigurasi)
            
        Note: Model harus sudah didownload sebelumnya.
        Gunakan: git clone https://huggingface.co/google/flan-t5-small
        """
        # Deteksi device: gunakan GPU jika tersedia untuk inference lebih cepat
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading Flan-T5-small: {model_name} on {self.device}")

        try:
            # ================================================================
            # STEP 1: Load Tokenizer
            # ================================================================
            # Tokenizer mengubah teks → token ID yang dipahami model
            logger.info("[Tokenizer] Loading tokenizer from local directory...")

            # local_files_only=True → WAJIB hanya load dari folder lokal
            # Ini mencegah download otomatis yang bisa gagal
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                local_files_only=True  # Tidak boleh download dari internet
            )

            logger.info("[Tokenizer] Loaded successfully")

            # ================================================================
            # STEP 2: Load Model
            # ================================================================
            # Model adalah neural network yang akan generate jawaban
            logger.info("[Model] Loading model weights from local directory...")

            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                local_files_only=True,  # Hanya dari lokal
                low_cpu_mem_usage=True  # Optimasi untuk RAM terbatas
            )

            logger.info("[Model] Weights loaded")

            # ================================================================
            # STEP 3: Setup Model
            # ================================================================
            # Pindahkan model ke device (CPU/GPU)
            self.model.to(self.device)
            
            # Set ke evaluation mode (nonaktifkan dropout, dll)
            # Penting untuk inference yang konsisten
            self.model.eval()
            
            logger.info("[Model] Ready on device")

        except Exception as e:
            # Error handling dengan pesan yang jelas
            print("\n=== LLM LOAD ERROR ===")
            print(f"Error loading model from: {model_name}")
            print(f"Details: {str(e)}")
            print("======================\n")

            raise RuntimeError("LLM failed to load. See details above.") from e


    def generate_answer(self, question: str, context: List[Dict[str, Any]]) -> str:
        """
        =======================================================================
        METHOD UTAMA: Generate jawaban berdasarkan pertanyaan dan konteks
        =======================================================================
        
        Alur:
        1. Bangun prompt terstruktur dengan konteks
        2. Tokenize prompt → input IDs
        3. Generate output dengan beam search
        4. Decode output → teks jawaban
        5. Bersihkan jawaban dari artefak
        
        Parameters:
        -----------
        question : str
            Pertanyaan dari user
            
        context : List[Dict]
            List dokumen relevan dari retriever
            Format: [{'document': {...}, 'score': ..., 'rank': ...}, ...]
            
        Returns:
        --------
        str
            Jawaban dalam bahasa natural
        """
        # Handle kasus tidak ada konteks
        if not context:
            return "I couldn't find relevant information to answer this question."

        try:
            # STEP 1: Bangun prompt terstruktur
            prompt = self._build_flan_t5_prompt(question, context)

            # STEP 2: Tokenize prompt
            # Mengubah teks → tensor ID yang dipahami model
            inputs = self.tokenizer(
                prompt,
                max_length=512,  # Batas panjang input (token)
                truncation=True,  # Potong jika terlalu panjang
                padding=True,  # Tambah padding jika perlu
                return_tensors="pt"  # Return PyTorch tensor
            ).to(self.device)  # Pindahkan ke device yang sama dengan model

            # STEP 3: Generate output
            # torch.no_grad() = tidak hitung gradient (hemat memory)
            with torch.no_grad():
                # Set seed untuk hasil yang konsisten/deterministik
                torch.manual_seed(42)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed(42)
                
                outputs = self.model.generate(
                    inputs.input_ids,  # Input token IDs
                    
                    # === PANJANG OUTPUT ===
                    max_length=200,  # Maksimum token output
                    min_length=10,  # Minimum token output
                    
                    # === BEAM SEARCH ===
                    # Beam search mencari sequence terbaik dengan melihat
                    # beberapa kandidat sekaligus (num_beams)
                    num_beams=4,  # Jumlah beam (kandidat)
                    early_stopping=True,  # Stop jika semua beam selesai
                    
                    # === ANTI-HALUSINASI ===
                    do_sample=False,  # DETERMINISTIK - output selalu sama
                    no_repeat_ngram_size=3,  # Cegah pengulangan 3-gram
                    
                    # === KONTROL OUTPUT ===
                    length_penalty=1.0  # Tidak ada penalty untuk panjang
                )

            # STEP 4: Decode output → teks
            answer = self.tokenizer.decode(
                outputs[0],  # Ambil output pertama
                skip_special_tokens=True  # Hilangkan token khusus (<pad>, <eos>)
            )
            
            # STEP 5: Bersihkan jawaban dan VALIDASI
            # Sekarang juga menerima context untuk fallback jika terdeteksi halusinasi
            return self._clean_flan_t5_answer(answer, context)

        except Exception as e:
            logger.error(f"Generation error: {e}")
            # Fallback: gunakan jawaban sederhana berdasarkan kategori
            return self._generate_fallback_answer(context)

    def _build_flan_t5_prompt(self, question: str, context: List[Dict[str, Any]]) -> str:
        """
        Membangun prompt SEDERHANA untuk Flan-T5-Small.
        
        PENTING: flan-t5-small adalah model kecil yang bekerja lebih baik
        dengan prompt PENDEK dan LANGSUNG. Prompt yang terlalu kompleks
        justru menyebabkan halusinasi.
        
        Format prompt yang efektif untuk flan-t5-small:
        - Langsung ke poin
        - Berikan konteks yang jelas
        - Pertanyaan sederhana
        """
        # Ambil konten dari top 2 dokumen saja (lebih fokus)
        context_parts = []
        for i, doc in enumerate(context[:2], 1):
            content = doc['document'].get('original_content', '')
            headline = doc['document'].get('original_headline', '')
            
            # Gunakan headline + content untuk konteks yang lebih kaya
            if headline:
                context_parts.append(f"{headline}. {content}")
            else:
                context_parts.append(content)
        
        # Gabungkan konteks
        context_text = " ".join(context_parts)
        
        # Batasi panjang konteks (flan-t5-small punya context window kecil)
        if len(context_text) > 500:
            context_text = context_text[:500]

        # Prompt SEDERHANA - flan-t5-small bekerja lebih baik dengan ini
        # Format: "Answer based on: [context]. Question: [question]"
        prompt = f"Answer based on the following news: {context_text}\n\nQuestion: {question}\nAnswer:"
        
        return prompt

    def _clean_flan_t5_answer(self, answer: str, context: List[Dict[str, Any]] = None) -> str:
        """
        VALIDASI KETAT untuk mendeteksi dan mencegah halusinasi.
        
        Strategi anti-halusinasi:
        1. Cek apakah kata-kata penting dalam jawaban ada di konteks
        2. Jika tidak → PASTI halusinasi → gunakan fallback
        3. Fallback = ambil langsung dari headline artikel
        """
        # Normalisasi
        answer = ' '.join(answer.split()).strip()
        
        # Jika tidak ada konteks, tidak bisa validasi
        if not context:
            return "I couldn't find relevant information in the articles."
        
        # === VALIDASI 1: Jawaban terlalu pendek atau multiple choice ===
        if not answer or len(answer) < 10:
            return self._get_fallback_from_context(context)
        
        if answer in ['A)', 'B)', 'C)', 'D)', 'A', 'B', 'C', 'D']:
            return self._get_fallback_from_context(context)
        
        # Hapus leading letter
        if len(answer) > 2 and answer[0].isalpha() and answer[1] == ')':
            answer = answer[2:].strip()
        
        # === VALIDASI 2: Cek apakah jawaban mengandung kata dari konteks ===
        # Ini adalah validasi UTAMA untuk mencegah halusinasi
        
        # Kumpulkan semua kata penting dari konteks
        context_words = set()
        for doc in context[:3]:
            doc_data = doc.get('document', {})
            headline = doc_data.get('original_headline', '').lower()
            content = doc_data.get('original_content', '').lower()
            
            # Ambil kata-kata (minimal 4 huruf untuk menghindari stopwords)
            for word in (headline + ' ' + content).split():
                word = ''.join(c for c in word if c.isalnum())
                if len(word) >= 4:
                    context_words.add(word)
        
        # Cek kata-kata dalam jawaban
        answer_words = []
        for word in answer.lower().split():
            word = ''.join(c for c in word if c.isalnum())
            if len(word) >= 4:
                answer_words.append(word)
        
        # Hitung berapa banyak kata jawaban yang ada di konteks
        if answer_words:
            overlap = sum(1 for w in answer_words if w in context_words)
            overlap_ratio = overlap / len(answer_words)
            
            # Jika kurang dari 30% kata ada di konteks → kemungkinan halusinasi
            if overlap_ratio < 0.3:
                return self._get_fallback_from_context(context)
        
        # === VALIDASI 3: Deteksi pola halusinasi umum ===
        hallucination_patterns = [
            " is a technology that",
            " is a company that", 
            " is a method that",
            " is a system that",
            " is a type of",
            " are a type of",
            " can be used to",
            "single-handed",  # nonsense pattern
            "swiss army",  # nonsense pattern
        ]
        
        answer_lower = answer.lower()
        for pattern in hallucination_patterns:
            if pattern in answer_lower:
                return self._get_fallback_from_context(context)
        
        # === VALIDASI PASSED ===
        # Pastikan diakhiri dengan tanda baca
        if answer and answer[-1] not in ['.', '!', '?', '"']:
            answer += '.'
        
        return answer[0].upper() + answer[1:] if answer else self._get_fallback_from_context(context)
    
    def _get_fallback_from_context(self, context: List[Dict[str, Any]]) -> str:
        """
        Generate jawaban LANGSUNG dari dokumen.
        Ini TIDAK MUNGKIN halusinasi karena diambil langsung dari data.
        
        Format: "According to [category] news: [headline]"
        """
        if not context:
            return "No relevant information found in the articles."
        
        # Ambil dari dokumen pertama (paling relevan setelah reranking)
        top_doc = context[0].get('document', {})
        headline = top_doc.get('original_headline', '')
        content = top_doc.get('original_content', '')
        category = top_doc.get('category', 'News')
        
        if headline:
            # Gunakan headline + kalimat pertama content jika ada
            first_sentence = ''
            if content:
                sentences = content.split('.')
                if sentences and len(sentences[0]) > 20:
                    first_sentence = '. ' + sentences[0].strip()
            
            return f"According to {category} news: {headline}{first_sentence}."
        
        elif content:
            # Gunakan 2 kalimat pertama dari konten
            sentences = content.split('.')
            result = '. '.join(sentences[:2]).strip()
            if result:
                return result + '.'
        
        return "Related articles were found but no specific answer could be extracted."

    def _generate_fallback_answer(self, context: List[Dict[str, Any]]) -> str:
        """
        Generate jawaban fallback jika generation gagal.
        
        Memberikan informasi bahwa dokumen relevan ditemukan
        meskipun tidak bisa generate jawaban lengkap.
        
        Parameters:
        -----------
        context : List[Dict]
            Dokumen yang ditemukan
            
        Returns:
        --------
        str
            Jawaban fallback yang informatif
        """
        # Ambil kategori unik dari dokumen yang ditemukan
        categories = list(set([doc['document']['category'] for doc in context]))
        return f"Based on news about {', '.join(categories)}, relevant information was found."
