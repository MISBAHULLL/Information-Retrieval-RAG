from typing import Dict, Any, List
import logging
import time
import threading
import sys
import gc
import torch

logger = logging.getLogger(__name__)

class RAGPipeline:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self._loading_spinner_active = False
        logger.info("RAG Pipeline initialized with lazy loading")

    def _show_loading_spinner(self, message: str, stop_event: threading.Event):
        """Show animated spinner during long operations"""
        spinner_chars = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
        i = 0

        while not stop_event.is_set():
            char = spinner_chars[i % len(spinner_chars)]
            sys.stdout.write(f'\r{message} {char}')
            sys.stdout.flush()
            time.sleep(0.1)
            i += 1

        # Clear the line
        sys.stdout.write('\r' + ' ' * (len(message) + 10) + '\r')
        sys.stdout.flush()

    def _safe_retrieve(self, question: str, k: int, timeout: int = 30) -> List[Dict[str, Any]]:
        """Safe document retrieval with timeout"""
        result = []
        stop_event = threading.Event()

        # Start spinner
        spinner_thread = threading.Thread(
            target=self._show_loading_spinner,
            args=("🔍 Searching documents", stop_event)
        )
        spinner_thread.start()

        # Start retrieval in separate thread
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

        # Stop spinner
        stop_event.set()
        spinner_thread.join()

        if retrieval_thread.is_alive():
            print(f"\r⚠️  Retrieval timeout after {timeout}s, using partial results")
            return result[:1] if result else []  # Return at least something

        return result

    def _safe_generate(self, question: str, context: List[Dict[str, Any]], timeout: int = 60) -> str:
        """Safe answer generation with timeout and memory management"""
        answer = ""
        stop_event = threading.Event()

        # Start spinner
        spinner_thread = threading.Thread(
            target=self._show_loading_spinner,
            args=("🤖 Generating answer", stop_event)
        )
        spinner_thread.start()

        # Clear memory before generation
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Start generation in separate thread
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

        # Wait with timeout
        generation_done.wait(timeout=timeout)

        # Stop spinner
        stop_event.set()
        spinner_thread.join()

        if not generation_done.is_set():
            print(f"\r⚠️  Generation timeout after {timeout}s")
            generation_thread.join(timeout=5)  # Give it a moment to clean up

            # Force cleanup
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
        """Generate fallback answer when LLM fails"""
        if not context:
            return f"I couldn't generate an answer due to an error: {str(error)[:100]}..."

        try:
            # Simple extractive answer from context
            top_doc = context[0]['document'] if context else {}
            if 'original_content' in top_doc:
                content = top_doc['original_content']
                # Take first sentence
                sentences = content.split('.')
                if len(sentences) > 1:
                    return sentences[0] + "."
                return content[:150] + "..."

            # If we have categories
            categories = list(set([doc['document'].get('category', '') for doc in context]))
            categories = [c for c in categories if c]
            if categories:
                return f"I found information about {', '.join(categories[:3])}. Please refine your question for more details."

            return "I found relevant information but couldn't generate a detailed answer. Please try a different question."

        except:
            return "I encountered an issue generating the answer. Please try again."

    def _generate_timeout_answer(self, context: List[Dict[str, Any]]) -> str:
        """Generate answer when generation times out"""
        if not context:
            return "Processing took too long. Please try a simpler question or check system resources."

        # Create a simple summary from context
        summaries = []
        for i, doc in enumerate(context[:2]):
            content = doc['document'].get('original_content', '')
            if content:
                # Take first 100 chars
                summary = content[:100].strip()
                if summary and not summary.endswith('.'):
                    summary += '...'
                summaries.append(summary)

        if summaries:
            return f"Based on news articles: {' '.join(summaries)}"

        return "Relevant information was found but generating a full answer took too long."

    def ask(self, question: str, k: int = 3) -> Dict[str, Any]:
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
            print(f"\n📝 Question: {question}")

            # Step 1: Retrieve documents with timeout
            retrieved_docs = self._safe_retrieve(question, k=k, timeout=30)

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

            print(f"📚 Found {len(retrieved_docs)} relevant documents")

            # Step 2: Generate answer with timeout
            answer = self._safe_generate(question, retrieved_docs, timeout=60)

            elapsed = time.time() - start_time

            print(f"\n✅ Answer generated in {elapsed:.1f}s")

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
            # Always clean up memory
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
