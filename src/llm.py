# -*- coding: utf-8 -*-
"""LLM - Generator Jawaban dengan Flan-T5."""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from typing import List, Dict, Any
import logging
import os

logger = logging.getLogger(__name__)
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'


class FlanT5SmallLLM:
    """Generator jawaban menggunakan model Flan-T5-Small."""
    
    def __init__(self, model_name="models/flan-t5-small"):
        """Inisialisasi Flan-T5 model dari folder lokal."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading Flan-T5-small: {model_name} on {self.device}")

        try:
            logger.info("[Tokenizer] Loading tokenizer from local directory...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            logger.info("[Tokenizer] Loaded successfully")

            logger.info("[Model] Loading model weights from local directory...")
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name, local_files_only=True, low_cpu_mem_usage=True
            )
            logger.info("[Model] Weights loaded")

            self.model.to(self.device)
            self.model.eval()
            logger.info("[Model] Ready on device")

        except Exception as e:
            print("\n=== LLM LOAD ERROR ===")
            print(f"Error loading model from: {model_name}")
            print(f"Details: {str(e)}")
            print("======================\n")
            raise RuntimeError("LLM failed to load. See details above.") from e

    def generate_answer(self, question: str, context: List[Dict[str, Any]]) -> str:
        """Generate jawaban berdasarkan pertanyaan dan konteks."""
        if not context:
            return "I couldn't find relevant information to answer this question."

        try:
            prompt = self._build_flan_t5_prompt(question, context)

            inputs = self.tokenizer(
                prompt, max_length=512, truncation=True, padding=True, return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                torch.manual_seed(42)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed(42)
                
                outputs = self.model.generate(
                    inputs.input_ids,
                    max_length=200,
                    min_length=10,
                    num_beams=4,
                    early_stopping=True,
                    do_sample=False,
                    no_repeat_ngram_size=3,
                    length_penalty=1.0
                )

            answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return self._clean_flan_t5_answer(answer, context)

        except Exception as e:
            logger.error(f"Generation error: {e}")
            return self._generate_fallback_answer(context)

    def _build_flan_t5_prompt(self, question: str, context: List[Dict[str, Any]]) -> str:
        """Bangun prompt sederhana untuk Flan-T5-Small."""
        context_parts = []
        for doc in context[:2]:
            content = doc['document'].get('original_content', '')
            headline = doc['document'].get('original_headline', '')
            if headline:
                context_parts.append(f"{headline}. {content}")
            else:
                context_parts.append(content)
        
        context_text = " ".join(context_parts)
        if len(context_text) > 500:
            context_text = context_text[:500]

        return f"Answer based on the following news: {context_text}\n\nQuestion: {question}\nAnswer:"

    def _clean_flan_t5_answer(self, answer: str, context: List[Dict[str, Any]] = None) -> str:
        """Validasi ketat untuk mendeteksi dan mencegah halusinasi."""
        answer = ' '.join(answer.split()).strip()
        
        if not context:
            return "I couldn't find relevant information in the articles."
        
        if not answer or len(answer) < 10:
            return self._get_fallback_from_context(context)
        
        if answer in ['A)', 'B)', 'C)', 'D)', 'A', 'B', 'C', 'D']:
            return self._get_fallback_from_context(context)
        
        if len(answer) > 2 and answer[0].isalpha() and answer[1] == ')':
            answer = answer[2:].strip()
        
        # Cek apakah jawaban mengandung kata dari konteks
        context_words = set()
        for doc in context[:3]:
            doc_data = doc.get('document', {})
            headline = doc_data.get('original_headline', '').lower()
            content = doc_data.get('original_content', '').lower()
            for word in (headline + ' ' + content).split():
                word = ''.join(c for c in word if c.isalnum())
                if len(word) >= 4:
                    context_words.add(word)
        
        answer_words = []
        for word in answer.lower().split():
            word = ''.join(c for c in word if c.isalnum())
            if len(word) >= 4:
                answer_words.append(word)
        
        if answer_words:
            overlap = sum(1 for w in answer_words if w in context_words)
            overlap_ratio = overlap / len(answer_words)
            if overlap_ratio < 0.3:
                return self._get_fallback_from_context(context)
        
        # Deteksi pola halusinasi umum
        hallucination_patterns = [
            " is a technology that", " is a company that", " is a method that",
            " is a system that", " is a type of", " are a type of",
            " can be used to", "single-handed", "swiss army",
        ]
        
        answer_lower = answer.lower()
        for pattern in hallucination_patterns:
            if pattern in answer_lower:
                return self._get_fallback_from_context(context)
        
        if answer and answer[-1] not in ['.', '!', '?', '"']:
            answer += '.'
        
        return answer[0].upper() + answer[1:] if answer else self._get_fallback_from_context(context)
    
    def _get_fallback_from_context(self, context: List[Dict[str, Any]]) -> str:
        """Generate jawaban langsung dari dokumen."""
        if not context:
            return "No relevant information found in the articles."
        
        top_doc = context[0].get('document', {})
        headline = top_doc.get('original_headline', '')
        content = top_doc.get('original_content', '')
        category = top_doc.get('category', 'News')
        
        if headline:
            first_sentence = ''
            if content:
                sentences = content.split('.')
                if sentences and len(sentences[0]) > 20:
                    first_sentence = '. ' + sentences[0].strip()
            return f"According to {category} news: {headline}{first_sentence}."
        
        elif content:
            sentences = content.split('.')
            result = '. '.join(sentences[:2]).strip()
            if result:
                return result + '.'
        
        return "Related articles were found but no specific answer could be extracted."

    def _generate_fallback_answer(self, context: List[Dict[str, Any]]) -> str:
        """Generate jawaban fallback jika generation gagal."""
        categories = list(set([doc['document']['category'] for doc in context]))
        return f"Based on news about {', '.join(categories)}, relevant information was found."
