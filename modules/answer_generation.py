"""
modules/answer_generation.py

Module 5 — Answer Generation (Polished Full Sentences)
Generates concise, readable answers for questions based on cleaned text.
"""

from typing import List, Dict
from transformers import pipeline
from functools import lru_cache
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pretrained extractive QA model
MODEL_NAME = "distilbert-base-cased-distilled-squad"


@lru_cache(maxsize=1)
def get_qa_pipeline(model_name: str = MODEL_NAME):
    """
    Create and cache a Hugging Face QA pipeline.
    """
    logger.info(f"Loading QA model: {model_name}")
    qa_pipeline = pipeline("question-answering", model=model_name, tokenizer=model_name, device=-1)
    return qa_pipeline


def polish_answer(question: str, raw_answer: str) -> str:
    """
    Convert a raw extracted answer into a full, readable sentence.
    """
    if not raw_answer or raw_answer.lower() in ["not found", "failed"]:
        return "Answer not found in context."

    # Simple template-based rephrasing
    if raw_answer[-1] not in ".!?":
        raw_answer += "."
    polished = f"Answer: {raw_answer}"
    return polished


def generate_answers_from_text(questions: List[str], context_text: str) -> List[Dict[str, str]]:
    """
    Generate polished answers for a list of questions using the provided context text.

    Returns a list of dictionaries:
        [{"question": ..., "answer": ...}, ...]
    """
    if not context_text or not questions:
        return []

    qa_pipeline = get_qa_pipeline()
    results = []

    for q in questions:
        try:
            output = qa_pipeline(question=q, context=context_text)
            raw_answer = output.get("answer", "").strip()
        except Exception as e:
            logger.exception("QA failed for question: %s", q)
            raw_answer = "Answer generation failed."

        polished = polish_answer(q, raw_answer)
        results.append({"question": q, "answer": polished})

    return results


# Quick test
if __name__ == "__main__":
    sample_text = (
        "Machine learning is a subset of artificial intelligence that allows computers "
        "to learn from data without being explicitly programmed. "
        "AI tasks include supervised learning, unsupervised learning, and reinforcement learning."
    )
    sample_questions = [
        "What is machine learning?",
        "Name a type of AI task."
    ]
    answers = generate_answers_from_text(sample_questions, sample_text)
    for i, a in enumerate(answers, 1):
        print(f"{i}. Q: {a['question']}\n   {a['answer']}\n")
