# modules/summarization.py
from transformers import pipeline

# Load the summarization pipeline
# First time it will download the model (~1.5GB for BART-large)
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_text(cleaned_text, max_length=150, min_length=40):
    """
    Summarize the cleaned text using a local Hugging Face model.

    Args:
        cleaned_text (str): Text to summarize
        max_length (int): Maximum tokens in summary
        min_length (int): Minimum tokens in summary

    Returns:
        str: Summarized text
    """
    # Hugging Face pipeline expects <=1024 tokens, so we may need chunking for long text
    summaries = []

    # Simple chunking: split by 1000 words
    words = cleaned_text.split()
    chunk_size = 1000
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        summary = summarizer(chunk, max_length=max_length, min_length=min_length, do_sample=False)
        summaries.append(summary[0]['summary_text'])

    # Combine all chunk summaries into one final summary
    final_summary = " ".join(summaries)
    return final_summary
