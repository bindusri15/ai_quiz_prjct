"""
modules/question_generation.py

Module 4 — Question Generation
Produces natural-language questions from cleaned text using a T5-style
question-generation model via Hugging Face `transformers`.

Usage:
    from modules.question_generation import generate_questions_from_text
    qlist = generate_questions_from_text(cleaned_text, max_questions=20)

Notes:
- Model download happens the first time the module runs (requires internet).
- Choose a smaller model for faster runs; replace `model_name` if you prefer.
"""

from typing import List, Tuple, Optional
from transformers import pipeline
from functools import lru_cache
import math
import logging

# Basic logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# You can change this model to another T5-style QG if you prefer.
# valhalla/t5-small-qg-hl is small and designed for QG (expects highlighted answers,
# but it still works reasonably when fed raw context). If you want answer-aware QG,
# you'll need an answer-extraction step (optional enhancement).
MODEL_NAME = "valhalla/t5-small-qg-hl"  # small and fast for development


@lru_cache(maxsize=1)
def get_qg_pipeline(model_name: str = MODEL_NAME):
    """
    Create and cache the question-generation pipeline.
    Returns a transformers text2text-generation pipeline.
    """
    logger.info(f"Loading question generation model: {model_name}")
    qg_pipeline = pipeline("text2text-generation", model=model_name, device=-1)
    return qg_pipeline


def _prepare_prompt_for_chunk(chunk: str) -> str:
    """
    Prepare model prompt. Different QG models may expect different formats.
    For valhalla/t5-small-qg-hl, the model often expects highlighted answer spans,
    but it can generate reasonable questions from context without highlights.
    Here we simply prepend an instruction to the chunk.
    """
    # Keep prompt short and explicit:
    prompt = "generate question: " + chunk.strip()
    return prompt


def _call_qg_model(chunk: str, qg_pipeline, max_length: int = 64) -> Optional[str]:
    """
    Call the QG model for a single chunk and return the generated question string.
    Returns None on error.
    """
    try:
        prompt = _prepare_prompt_for_chunk(chunk)
        outputs = qg_pipeline(prompt, max_length=max_length, num_return_sequences=1, do_sample=False)
        if isinstance(outputs, list) and len(outputs) > 0:
            text = outputs[0].get("generated_text") or outputs[0].get("text") or outputs[0].get("summary_text")
            if text:
                return text.strip()
        return None
    except Exception as e:
        logger.exception("QG model call failed: %s", e)
        return None


def generate_questions_from_text(
    cleaned_text: str,
    max_questions: int = 10,
    chunk_words: int = 150,
    max_model_output_length: int = 64
) -> List[str]:
    """
    Generate a list of questions from the cleaned_text.

    Args:
        cleaned_text (str): Preprocessed/cleaned document text (use your clean_text()).
        max_questions (int): Total number of questions to return (across chunks).
        chunk_words (int): How many words to include per chunk passed to the model.
        max_model_output_length (int): Max length (tokens) for model output.

    Returns:
        List[str]: Deduplicated questions (strings), up to max_questions in length.
    """
    if not cleaned_text or not cleaned_text.strip():
        return []

    # Get pipeline (cached)
    qg_pipeline = get_qg_pipeline()

    words = cleaned_text.split()
    total_words = len(words)
    num_chunks = max(1, math.ceil(total_words / chunk_words))

    questions = []
    for i in range(0, total_words, chunk_words):
        chunk = " ".join(words[i:i + chunk_words]).strip()
        if not chunk:
            continue

        q = _call_qg_model(chunk, qg_pipeline, max_length=max_model_output_length)
        if q:
            # Basic cleaning: remove stray newlines and redundant spaces
            q = " ".join(q.split())
            # Sometimes models return multiple sentences; keep only the first sentence as the question
            if "?" in q:
                q = q.split("?")[0].strip() + "?"
            else:
                # ensure question mark
                if not q.endswith("?"):
                    q = q.rstrip(".") + "?"
            questions.append(q)

        # stop early if reached desired count
        if len(questions) >= max_questions:
            break

    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for item in questions:
        if item.lower() not in seen:
            deduped.append(item)
            seen.add(item.lower())

    # If we still have fewer than requested, attempt to generate more by sliding window
    if len(deduped) < max_questions:
        # slide with overlap of half-chunk (simple approach)
        step = max(1, chunk_words // 2)
        for start in range(step, max(1, total_words - chunk_words + 1), step):
            chunk = " ".join(words[start:start + chunk_words]).strip()
            if not chunk:
                continue
            q = _call_qg_model(chunk, qg_pipeline, max_length=max_model_output_length)
            if q:
                q = " ".join(q.split())
                if "?" in q:
                    q = q.split("?")[0].strip() + "?"
                else:
                    if not q.endswith("?"):
                        q = q.rstrip(".") + "?"
                if q.lower() not in seen:
                    deduped.append(q)
                    seen.add(q.lower())
            if len(deduped) >= max_questions:
                break

    return deduped[:max_questions]


def generate_questions_with_sources(
    cleaned_text: str,
    max_questions: int = 10,
    chunk_words: int = 150,
    **kwargs
) -> List[Tuple[str, str]]:
    """
    Variant that returns (question, source_chunk) tuples so the UI can show context for each question.

    Returns:
        List[Tuple[question, chunk_text]]
    """
    if not cleaned_text or not cleaned_text.strip():
        return []

    words = cleaned_text.split()
    total_words = len(words)
    results: List[Tuple[str, str]] = []

    qg_pipeline = get_qg_pipeline()
    for i in range(0, total_words, chunk_words):
        chunk = " ".join(words[i:i + chunk_words]).strip()
        if not chunk:
            continue
        q = _call_qg_model(chunk, qg_pipeline, **kwargs)
        if q:
            q = " ".join(q.split())
            if "?" in q:
                q = q.split("?")[0].strip() + "?"
            else:
                if not q.endswith("?"):
                    q = q.rstrip(".") + "?"
            results.append((q, chunk))
        if len(results) >= max_questions:
            break

    # Dedup and limit
    seen = set()
    deduped_results = []
    for q, chunk in results:
        if q.lower() not in seen:
            deduped_results.append((q, chunk))
            seen.add(q.lower())
    return deduped_results[:max_questions]


# Quick test helper (only runs when module executed directly)
if __name__ == "__main__":
    sample = (
        "Machine learning is a field of artificial intelligence that uses statistical techniques "
        "to give computer systems the ability to 'learn' with data, without being explicitly programmed. "
        "The name machine learning was coined in 1959 by Arthur Samuel. Machine learning tasks are generally "
        "classified into supervised learning, unsupervised learning, and reinforcement learning."
    )
    qs = generate_questions_from_text(sample, max_questions=5, chunk_words=40)
    for i, q in enumerate(qs, 1):
        print(f"{i}. {q}")
