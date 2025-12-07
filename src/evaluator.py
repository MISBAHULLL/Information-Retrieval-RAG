from rouge_score import rouge_scorer
from typing import List, Dict, Any
import numpy as np
import logging

logger = logging.getLogger(__name__)

class RAGEvaluator:
    def __init__(self):
        try:
            self.scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
            logger.info("ROUGE scorer initialized")
        except Exception as e:
            logger.error(f"Error initializing ROUGE scorer: {e}")
            self.scorer = None

    def calculate_recall_at_k(self, retrieved_docs: List[Dict], relevant_terms: List[str], k: int = 5) -> float:
        if not retrieved_docs or not relevant_terms:
            return 0.0

        retrieved_content = " ".join([doc['document']['original_content'] for doc in retrieved_docs[:k]]).lower()

        matches = 0
        for term in relevant_terms:
            if term.lower() in retrieved_content:
                matches += 1

        recall = matches / len(relevant_terms) if relevant_terms else 0
        return recall

    def calculate_rouge_l(self, generated_answer: str, reference_answer: str) -> float:
        if self.scorer is None or not generated_answer or not reference_answer:
            return 0.0

        try:
            scores = self.scorer.score(reference_answer, generated_answer)
            return scores['rougeL'].fmeasure
        except Exception as e:
            logger.error(f"Error calculating ROUGE-L: {e}")
            return 0.0

    def evaluate_retrieval(self, eval_queries: List[Dict], retriever, k: int = 5) -> Dict[str, float]:
        if not eval_queries:
            return {"recall@5": 0.0, "std_recall": 0.0}

        recall_scores = []

        for query_data in eval_queries:
            retrieved = retriever.retrieve(query_data['question'], k=k)
            recall = self.calculate_recall_at_k(retrieved, query_data['relevant_terms'], k)
            recall_scores.append(recall)

        return {
            "recall@5": np.mean(recall_scores),
            "std_recall": np.std(recall_scores) if len(recall_scores) > 1 else 0.0
        }

    def evaluate_generation(self, eval_queries: List[Dict], rag_pipeline) -> Dict[str, float]:
        if not eval_queries:
            return {"rouge_l": 0.0, "std_rouge": 0.0}

        rouge_scores = []

        for query_data in eval_queries:
            result = rag_pipeline.ask(query_data['question'])
            rouge_score = self.calculate_rouge_l(result['answer'], query_data['reference_answer'])
            rouge_scores.append(rouge_score)

        return {
            "rouge_l": np.mean(rouge_scores),
            "std_rouge": np.std(rouge_scores) if len(rouge_scores) > 1 else 0.0
        }
