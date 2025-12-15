# -*- coding: utf-8 -*-
"""RAG Pipeline - Orchestrator utama sistem RAG."""

from typing import Dict, Any, List
import logging
import time
import threading
import sys
import gc
import torch

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Orchestrator yang menggabungkan Retriever, Reranker, dan LLM."""
    
    def __init__(self, retriever, llm, reranker=None):
        self.retriever = retriever
        self.llm = llm
        self.reranker = reranker
        self._loading_spinner_active = False
        logger.info(f"RAG Pipeline initialized (reranker: {'enabled' if reranker else 'disabled'})")

    def _show_loading_spinner(self, message: str, stop_event: threading.Event):
        """Tampilkan spinner animasi."""
        spinner_chars = ['|', '/', '-', '\\']
        i = 0
        while not stop_event.is_set():
            char = spinner_chars[i % len(spinner_chars)]
            sys.stdout.write(f'\r{message} {char}')
            sys.stdout.flush()
            time.sleep(0.1)
            i += 1
        sys.stdout.write('\r' + ' ' * (len(message) + 10) + '\r')
        sys.stdout.flush()

    def _safe_retrieve(self, question: str, k: int, timeout: int = 30) -> List[Dict[str, Any]]:
        """Retrieval dengan timeout."""
        result = []
        stop_event = threading.Event()

        spinner_thread = threading.Thread(
            target=self._show_loading_spinner,
            args=("Searching documents", stop_event)
        )
        spinner_thread.start()

        def retrieve_docs():
            nonlocal result
            try:
                result = self.retriever.retrieve(question, k=k)
            except Exception as e:
                logger.error(f"Retrieval error: {e}")
                result = []

        retrieval_thread = threading.Thread(target=retrieve_docs)
        retrieval_thread.start()
        retrieval_thread.join(timeout=timeout)

        stop_event.set()
        spinner_thread.join()

        if retrieval_thread.is_alive():
            print(f"\r[WARNING] Retrieval timeout after {timeout}s, using partial results")
            return result[:1] if result else []

        return result

    def _safe_generate(self, question: str, context: List[Dict[str, Any]], timeout: int = 60) -> str:
        """Generation dengan timeout dan memory management."""
        answer = ""
        stop_event = threading.Event()

        spinner_thread = threading.Thread(
            target=self._show_loading_spinner,
            args=("Generating answer", stop_event)
        )
        spinner_thread.start()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        generation_done = threading.Event()

        def generate_answer():
            nonlocal answer
            try:
                answer = self.llm.generate_answer(question, context)
            except Exception as e:
                logger.error(f"Generation error: {e}")
                answer = self._generate_fallback_answer(context, e)
            finally:
                generation_done.set()

        generation_thread = threading.Thread(target=generate_answer)
        generation_thread.start()
        generation_done.wait(timeout=timeout)

        stop_event.set()
        spinner_thread.join()

        if not generation_done.is_set():
            print(f"\r[WARNING] Generation timeout after {timeout}s")
            generation_thread.join(timeout=5)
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
        """Generate jawaban fallback jika LLM gagal."""
        if not context:
            return f"I couldn't generate an answer due to an error: {str(error)[:100]}..."

        try:
            top_doc = context[0]['document'] if context else {}
            if 'original_content' in top_doc:
                content = top_doc['original_content']
                sentences = content.split('.')
                if len(sentences) > 1:
                    return sentences[0] + "."
                return content[:150] + "..."

            categories = list(set([doc['document'].get('category', '') for doc in context]))
            categories = [c for c in categories if c]
            if categories:
                return f"I found information about {', '.join(categories[:3])}. Please refine your question for more details."

            return "I found relevant information but couldn't generate a detailed answer. Please try a different question."
        except:
            return "I encountered an issue generating the answer. Please try again."

    def _generate_timeout_answer(self, context: List[Dict[str, Any]]) -> str:
        """Generate jawaban jika generation timeout."""
        if not context:
            return "Processing took too long. Please try a simpler question or check system resources."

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
        """Tanya jawab dengan RAG - method utama."""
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

            retrieve_k = k * 3 if self.reranker else k
            retrieved_docs = self._safe_retrieve(question, k=retrieve_k, timeout=30)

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

            if self.reranker is not None:
                print("Re-ranking documents...")
                retrieved_docs = self.reranker.rerank(question, retrieved_docs, top_k=k)
                print(f"Re-ranked to top {len(retrieved_docs)} documents")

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
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
