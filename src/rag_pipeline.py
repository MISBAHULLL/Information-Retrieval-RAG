# -*- coding: utf-8 -*-
"""
=============================================================================
RAG_PIPELINE.PY - Orchestrator Utama Sistem RAG
=============================================================================

File ini adalah "otak" yang mengkoordinasikan seluruh alur RAG:
    Pertanyaan → Retrieval → Re-ranking → Generation → Jawaban

FITUR UTAMA:
============
1. Safe Retrieval - dengan timeout untuk mencegah hang
2. Safe Generation - dengan timeout dan memory management
3. Loading Spinner - feedback visual saat proses
4. Error Handling - fallback jika terjadi error
5. Memory Management - cleanup setelah generation

ALUR LENGKAP:
=============
1. User ask() dengan pertanyaan
2. _safe_retrieve() → ambil dokumen dengan timeout
3. reranker.rerank() → filter dokumen terbaik (jika aktif)
4. _safe_generate() → buat jawaban dengan timeout
5. Return hasil lengkap

=============================================================================
"""

from typing import Dict, Any, List  # Type hints
import logging  # Untuk logging
import time  # Untuk timing dan timeout
import threading  # Untuk operasi async dengan timeout
import sys  # Akses stdout
import gc  # Garbage collector untuk memory management
import torch  # PyTorch untuk cleanup GPU memory

# Setup logger
logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    ==========================================================================
    CLASS: RAGPipeline
    ==========================================================================
    
    Orchestrator yang menggabungkan Retriever, Reranker, dan LLM.
    
    Alur dalam pipeline:
    1. Terima pertanyaan
    2. Retrieve dokumen relevan
    3. Re-rank jika diaktifkan
    4. Generate jawaban
    5. Return hasil
    
    Contoh penggunaan:
        pipeline = RAGPipeline(retriever, llm, reranker)
        result = pipeline.ask("What is Tesla?", k=3)
    """
    
    def __init__(self, retriever, llm, reranker=None):
        """
        Inisialisasi RAG Pipeline.
        
        Parameters:
        -----------
        retriever : HybridRetriever atau DocumentRetriever
            Komponen untuk mencari dokumen relevan
            
        llm : FlanT5SmallLLM
            Komponen untuk generate jawaban
            
        reranker : DocumentReranker atau None
            Komponen untuk re-ranking (optional)
        """
        self.retriever = retriever
        self.llm = llm
        self.reranker = reranker  # Bisa None jika tidak pakai reranker
        self._loading_spinner_active = False  # Flag untuk spinner
        
        logger.info(f"RAG Pipeline initialized (reranker: {'enabled' if reranker else 'disabled'})")

    def _show_loading_spinner(self, message: str, stop_event: threading.Event):
        """
        Menampilkan spinner animasi selama proses panjang.
        
        Memberikan feedback visual ke user bahwa sistem sedang bekerja.
        
        Parameters:
        -----------
        message : str
            Pesan yang ditampilkan bersama spinner
            
        stop_event : threading.Event
            Event untuk menghentikan spinner
        """
        # Karakter spinner yang akan berputar
        spinner_chars = ['|', '/', '-', '\\']
        i = 0

        # Loop sampai event di-set
        while not stop_event.is_set():
            char = spinner_chars[i % len(spinner_chars)]
            # \r = carriage return, kembali ke awal baris
            sys.stdout.write(f'\r{message} {char}')
            sys.stdout.flush()
            time.sleep(0.1)  # Update setiap 100ms
            i += 1

        # Bersihkan baris setelah selesai
        sys.stdout.write('\r' + ' ' * (len(message) + 10) + '\r')
        sys.stdout.flush()

    def _safe_retrieve(self, question: str, k: int, timeout: int = 30) -> List[Dict[str, Any]]:
        """
        Retrieval dengan timeout untuk mencegah hang.
        
        Menggunakan thread terpisah untuk retrieval, sehingga bisa
        di-timeout jika terlalu lama.
        
        Parameters:
        -----------
        question : str
            Pertanyaan dari user
            
        k : int
            Jumlah dokumen yang dicari
            
        timeout : int
            Batas waktu dalam detik
            
        Returns:
        --------
        List[Dict]
            Dokumen yang ditemukan (bisa kosong jika timeout)
        """
        result = []
        stop_event = threading.Event()

        # Mulai spinner di thread terpisah
        spinner_thread = threading.Thread(
            target=self._show_loading_spinner,
            args=("Searching documents", stop_event)
        )
        spinner_thread.start()

        # Fungsi retrieval yang akan di-run di thread terpisah
        def retrieve_docs():
            nonlocal result  # Akses variabel di luar scope
            try:
                result = self.retriever.retrieve(question, k=k)
            except Exception as e:
                logger.error(f"Retrieval error: {e}")
                result = []

        # Jalankan retrieval di thread terpisah
        retrieval_thread = threading.Thread(target=retrieve_docs)
        retrieval_thread.start()
        
        # Tunggu dengan timeout
        retrieval_thread.join(timeout=timeout)

        # Stop spinner
        stop_event.set()
        spinner_thread.join()

        # Cek apakah retrieval selesai atau timeout
        if retrieval_thread.is_alive():
            print(f"\r[WARNING] Retrieval timeout after {timeout}s, using partial results")
            return result[:1] if result else []  # Return hasil parsial

        return result

    def _safe_generate(self, question: str, context: List[Dict[str, Any]], timeout: int = 60) -> str:
        """
        Generation dengan timeout dan memory management.
        
        LLM generation bisa lambat terutama di CPU. Method ini:
        1. Jalankan generation dengan timeout
        2. Cleanup memory setelah selesai
        3. Gunakan fallback jika timeout/error
        
        Parameters:
        -----------
        question : str
            Pertanyaan dari user
            
        context : List[Dict]
            Dokumen konteks untuk jawaban
            
        timeout : int
            Batas waktu dalam detik
            
        Returns:
        --------
        str
            Jawaban dari LLM (atau fallback message)
        """
        answer = ""
        stop_event = threading.Event()

        # Mulai spinner
        spinner_thread = threading.Thread(
            target=self._show_loading_spinner,
            args=("Generating answer", stop_event)
        )
        spinner_thread.start()

        # Cleanup memory sebelum generation
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Event untuk track apakah generation selesai
        generation_done = threading.Event()

        def generate_answer():
            nonlocal answer
            try:
                # Panggil method generate dari LLM
                answer = self.llm.generate_answer(question, context)
            except Exception as e:
                logger.error(f"Generation error: {e}")
                # Gunakan fallback jika error
                answer = self._generate_fallback_answer(context, e)
            finally:
                generation_done.set()

        # Jalankan generation di thread terpisah
        generation_thread = threading.Thread(target=generate_answer)
        generation_thread.start()

        # Tunggu dengan timeout
        generation_done.wait(timeout=timeout)

        # Stop spinner
        stop_event.set()
        spinner_thread.join()

        # Handle timeout
        if not generation_done.is_set():
            print(f"\r[WARNING] Generation timeout after {timeout}s")
            generation_thread.join(timeout=5)  # Beri waktu cleanup

            # Force cleanup jika perlu
            if hasattr(self.llm, 'model'):
                try:
                    del self.llm.model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except:
                    pass

            return self._generate_timeout_answer(context)

        generation_thread.join()
        return answer

    def _generate_fallback_answer(self, context: List[Dict[str, Any]], error: Exception) -> str:
        """
        Generate jawaban fallback jika LLM gagal.
        
        Memberikan respons yang informatif meskipun generation gagal.
        
        Parameters:
        -----------
        context : List[Dict]
            Dokumen yang ditemukan
            
        error : Exception
            Error yang terjadi
            
        Returns:
        --------
        str
            Jawaban fallback
        """
        if not context:
            return f"I couldn't generate an answer due to an error: {str(error)[:100]}..."

        try:
            # Coba ekstrak dari dokumen pertama
            top_doc = context[0]['document'] if context else {}
            if 'original_content' in top_doc:
                content = top_doc['original_content']
                # Ambil kalimat pertama
                sentences = content.split('.')
                if len(sentences) > 1:
                    return sentences[0] + "."
                return content[:150] + "..."

            # Fallback ke kategori
            categories = list(set([doc['document'].get('category', '') for doc in context]))
            categories = [c for c in categories if c]
            if categories:
                return f"I found information about {', '.join(categories[:3])}. Please refine your question for more details."

            return "I found relevant information but couldn't generate a detailed answer. Please try a different question."

        except:
            return "I encountered an issue generating the answer. Please try again."

    def _generate_timeout_answer(self, context: List[Dict[str, Any]]) -> str:
        """
        Generate jawaban jika generation timeout.
        
        Memberikan ringkasan dari dokumen yang ditemukan.
        
        Parameters:
        -----------
        context : List[Dict]
            Dokumen yang ditemukan
            
        Returns:
        --------
        str
            Jawaban ringkasan
        """
        if not context:
            return "Processing took too long. Please try a simpler question or check system resources."

        # Buat ringkasan dari dokumen
        summaries = []
        for i, doc in enumerate(context[:2]):
            content = doc['document'].get('original_content', '')
            if content:
                summary = content[:100].strip()
                if summary and not summary.endswith('.'):
                    summary += '...'
                summaries.append(summary)

        if summaries:
            return f"Based on news articles: {' '.join(summaries)}"

        return "Relevant information was found but generating a full answer took too long."

    def ask(self, question: str, k: int = 3) -> Dict[str, Any]:
        """
        =======================================================================
        METHOD UTAMA: Tanya jawab dengan RAG
        =======================================================================
        
        Alur lengkap:
        1. Validasi input
        2. Retrieve dokumen (dengan timeout)
        3. Re-rank jika tersedia
        4. Generate jawaban (dengan timeout)
        5. Return hasil lengkap
        
        Parameters:
        -----------
        question : str
            Pertanyaan dari user
            
        k : int
            Jumlah dokumen yang diambil
            
        Returns:
        --------
        Dict
            Dictionary dengan keys:
            - question: pertanyaan original
            - answer: jawaban yang di-generate
            - retrieved_documents: dokumen yang ditemukan
            - num_retrieved: jumlah dokumen
            - processing_time: waktu proses
            - status: status eksekusi
        """
        # =====================================================================
        # STEP 0: Validasi input
        # =====================================================================
        if not question or not question.strip():
            return {
                "question": question,
                "answer": "Please provide a valid question.",
                "retrieved_documents": [],
                "num_retrieved": 0,
                "status": "invalid_input"
            }

        start_time = time.time()
        status = "success"

        try:
            print(f"\nQuestion: {question}")

            # =================================================================
            # STEP 1: Retrieve dokumen
            # =================================================================
            # Jika pakai reranker, ambil lebih banyak kandidat
            retrieve_k = k * 3 if self.reranker else k
            retrieved_docs = self._safe_retrieve(question, k=retrieve_k, timeout=30)

            # Handle tidak ada dokumen
            if not retrieved_docs:
                elapsed = time.time() - start_time
                return {
                    "question": question,
                    "answer": "I couldn't find any relevant information to answer your question.",
                    "retrieved_documents": [],
                    "num_retrieved": 0,
                    "processing_time": f"{elapsed:.1f}s",
                    "status": "no_documents_found"
                }

            print(f"Found {len(retrieved_docs)} relevant documents")

            # =================================================================
            # STEP 2: Re-rank jika tersedia
            # =================================================================
            if self.reranker is not None:
                print("Re-ranking documents...")
                retrieved_docs = self.reranker.rerank(question, retrieved_docs, top_k=k)
                print(f"Re-ranked to top {len(retrieved_docs)} documents")

            # =================================================================
            # STEP 3: Generate jawaban
            # =================================================================
            answer = self._safe_generate(question, retrieved_docs, timeout=60)

            elapsed = time.time() - start_time

            print(f"\n[OK] Answer generated in {elapsed:.1f}s")

            return {
                "question": question,
                "answer": answer,
                "retrieved_documents": retrieved_docs,
                "num_retrieved": len(retrieved_docs),
                "processing_time": f"{elapsed:.1f}s",
                "status": status
            }

        except Exception as e:
            logger.error(f"Error in RAG pipeline: {e}", exc_info=True)
            elapsed = time.time() - start_time

            return {
                "question": question,
                "answer": "I encountered an unexpected error while processing your question. Please try again.",
                "retrieved_documents": [],
                "num_retrieved": 0,
                "processing_time": f"{elapsed:.1f}s",
                "status": f"error: {str(e)[:50]}"
            }
        finally:
            # ===== CLEANUP MEMORY =====
            # Selalu cleanup memory setelah selesai
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
