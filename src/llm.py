from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from typing import List, Dict, Any
import logging
import sys
import os

logger = logging.getLogger(__name__)
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

class FlanT5SmallLLM:
    def __init__(self, model_name="models/flan-t5-small"):
        """Initialize Flan-T5-small model for text generation"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading Flan-T5-small: {model_name} on {self.device}")

        try:
            logger.info("[Tokenizer] Loading tokenizer from local directory...")

            # ⛔ WAJIB: hanya load file lokal
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                local_files_only=True
            )

            logger.info("[Tokenizer] Loaded successfully")

            logger.info("[Model] Loading model weights from local directory...")

            # ⛔ WAJIB: hanya load file lokal
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                local_files_only=True,
                low_cpu_mem_usage=True
            )

            logger.info("[Model] Weights loaded")

            self.model.to(self.device)
            self.model.eval()
            logger.info("[Model] Ready on device")

        except Exception as e:
            # Print error jelas langsung ke console
            print("\n=== LLM LOAD ERROR ===")
            print(f"Error loading model from: {model_name}")
            print(f"Details: {str(e)}")
            print("======================\n")

            raise RuntimeError("LLM failed to load. See details above.") from e


    def generate_answer(self, question: str, context: List[Dict[str, Any]]) -> str:
        if not context:
            return "I couldn't find relevant information to answer this question."

        try:
            prompt = self._build_flan_t5_prompt(question, context)

            inputs = self.tokenizer(
                prompt,
                max_length=512,
                truncation=True,
                padding=True,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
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
            return self._clean_flan_t5_answer(answer)

        except Exception as e:
            logger.error(f"Generation error: {e}")
            return self._generate_fallback_answer(context)

    def _build_flan_t5_prompt(self, question: str, context: List[Dict[str, Any]]) -> str:
        # Get top 2 most relevant documents
        context_parts = []
        for i, doc in enumerate(context[:2], 1):
            content = doc['document']['original_content']
            context_parts.append(f"[{i}] {content}")
        
        context_text = "\n".join(context_parts)
        if len(context_text) > 600:
            context_text = context_text[:600] + "..."

        return (
            "Answer the question based only on the given context. "
            "Provide a complete and specific answer.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

    def _clean_flan_t5_answer(self, answer: str) -> str:
        answer = ' '.join(answer.split()).strip()
        
        # Remove common hallucination patterns
        if answer in ['A)', 'B)', 'C)', 'D)', 'A', 'B', 'C', 'D']:
            return "The information is not clearly stated in the available documents."
        
        # Remove leading letters like "A) "
        if len(answer) > 2 and answer[0].isalpha() and answer[1] == ')':
            answer = answer[2:].strip()
        
        if not answer or len(answer) < 5:
            return "The information is not clearly stated in the available documents."
        
        if answer and answer[-1] not in ['.', '!', '?']:
            answer += '.'
        
        return answer[0].upper() + answer[1:] if answer else answer

    def _generate_fallback_answer(self, context: List[Dict[str, Any]]) -> str:
        categories = list(set([doc['document']['category'] for doc in context]))
        return f"Based on news about {', '.join(categories)}, relevant information was found."
