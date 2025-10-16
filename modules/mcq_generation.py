"""
modules/mcq_generation.py

Module 7 — Multiple-Choice Question (MCQ) Generation
Generates MCQs with 1 correct answer and 3 distractors using polished answers.
"""

from typing import List, Dict
import random
from nltk.corpus import wordnet
import nltk

# Ensure WordNet is downloaded
nltk.download('wordnet')
nltk.download('omw-1.4')


def generate_distractors(answer: str, max_distractors: int = 3) -> List[str]:
    """
    Generate plausible distractors for a given answer using WordNet synonyms.
    """
    distractors = set()
    words = answer.split()
    for word in words:
        synsets = wordnet.synsets(word)
        for syn in synsets:
            for lemma in syn.lemmas():
                lemma_name = lemma.name().replace("_", " ")
                if lemma_name.lower() != word.lower() and lemma_name not in distractors:
                    distractors.add(lemma_name)
                if len(distractors) >= max_distractors:
                    break
            if len(distractors) >= max_distractors:
                break
        if len(distractors) >= max_distractors:
            break

    # Fallback: random placeholder if not enough distractors
    while len(distractors) < max_distractors:
        distractors.add(f"Option {len(distractors)+1}")

    return list(distractors)[:max_distractors]


def generate_mcqs(questions: List[str], answers: List[str], max_mcqs: int = 10) -> List[Dict]:
    """
    Generate MCQs from questions and their polished answers.

    Args:
        questions (List[str]): Questions from Module 4
        answers (List[str]): Polished answers from Module 5
        max_mcqs (int): Maximum number of MCQs to generate

    Returns:
        List[Dict]: Each dict contains question, options, answer
    """
    mcqs = []

    for q, a in zip(questions[:max_mcqs], answers[:max_mcqs]):
        answer_text = a.replace("Answer: ", "").strip()  # remove template prefix
        distractors = generate_distractors(answer_text)
        options = distractors + [answer_text]
        random.shuffle(options)
        mcq = {
            "question": q,
            "options": options,
            "answer": answer_text
        }
        mcqs.append(mcq)

    return mcqs


# Quick test
if __name__ == "__main__":
    sample_questions = [
        "What is machine learning?",
        "Name a type of AI task."
    ]
    sample_answers = [
        "Answer: Machine learning is a subset of artificial intelligence that allows computers to learn from data.",
        "Answer: AI tasks include supervised learning, unsupervised learning, and reinforcement learning."
    ]
    mcqs = generate_mcqs(sample_questions, sample_answers)

    for i, m in enumerate(mcqs, 1):
        print(f"{i}. Q: {m['question']}")
        for j, opt in enumerate(m['options']):
            print(f"   {chr(65+j)}. {opt}")
        print(f"   ✅ Answer: {m['answer']}\n")
