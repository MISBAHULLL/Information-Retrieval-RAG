from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class FlanT5SmallLLM:
    def __init__(self, model_name="google/flan-t5-small"):
        """Initialize Flan-T5-small model for text generation"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading Flan-T5-small: {model_name} on {self.device}")

        try:
            self.tokenizer = T5Tokenizer.from_pretrained(model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"✅ Flan-T5-small loaded successfully: {model_name}")
        except Exception as e:
            logger.error(f"Error loading Flan-T5-small: {e}")
            raise

    def generate_answer(self, question: str, context: List[Dict[str, Any]]) -> str:
        """Generate answer using Flan-T5-small with RAG context"""
        if not context:
            return "I couldn't find relevant information to answer this question."

        try:
            # Prepare context and build prompt for Flan-T5
            prompt = self._build_flan_t5_prompt(question, context)

            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                max_length=512,
                truncation=True,
                padding=True,
                return_tensors="pt"
            ).to(self.device)

            # Generate with Flan-T5-small
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs.input_ids,
                    max_length=150,  # Smaller for faster generation
                    num_beams=3,     # Reduced beams for speed
                    early_stopping=True,
                    temperature=0.7,
                    do_sample=False,
                    no_repeat_ngram_size=2
                )

            # Decode output
            answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return self._clean_flan_t5_answer(answer)

        except Exception as e:
            logger.error(f"Error in Flan-T5-small generation: {e}")
            return self._generate_fallback_answer(context)

    def _build_flan_t5_prompt(self, question: str, context: List[Dict[str, Any]]) -> str:
        """Build prompt optimized for Flan-T5"""
        # Prepare context text
        context_text = " ".join([
            doc['document']['original_content']
            for doc in context[:2]  # Use top 2 documents
        ])

        # Truncate context if too long
        if len(context_text) > 500:
            context_text = context_text[:500] + "..."

        # Flan-T5 works well with instruction prompts
        prompt = f"""Based on the following context, answer the question.

Context: {context_text}

Question: {question}

Answer: """

        return prompt

    def _clean_flan_t5_answer(self, answer: str) -> str:
        """Clean Flan-T5 output"""
        # Remove extra whitespace
        answer = ' '.join(answer.split())

        # Ensure proper punctuation
        if answer and answer[-1] not in ['.', '!', '?']:
            answer += '.'

        # Capitalize first letter
        if answer:
            answer = answer[0].upper() + answer[1:]

        return answer

    def _generate_fallback_answer(self, context: List[Dict[str, Any]]) -> str:
        """Fallback answer without generation"""
        if not context:
            return "I couldn't find relevant information to answer this question."

        categories = list(set([doc['document']['category'] for doc in context]))
        return f"Based on news articles about {', '.join(categories)}, relevant information was found."
