import re
import nltk
nltk.download('punkt')
from nltk.tokenize import sent_tokenize
import wordninja

def clean_text(text):
    """
    Clean text:
    1. Fix spacing around punctuation.
    2. Split concatenated words.
    3. Remove extra spaces and newlines.
    """
    # Remove newlines
    text = text.replace("\n", " ")
    
    # Replace multiple spaces with single space
    text = re.sub(r'\s+', ' ', text)
    
    # Add space after punctuation if missing
    text = re.sub(r'([.,;:!?])(?=[^\s])', r'\1 ', text)
    
    # Split concatenated words
    words = text.split()
    fixed_words = []
    for word in words:
        if len(word) > 15 or not word.isascii():  # likely concatenated
            split_words = wordninja.split(word)
            fixed_words.extend(split_words)
        else:
            fixed_words.append(word)
    
    return " ".join(fixed_words)

def split_into_sentences(text):
    """
    Split text into sentences using NLTK.
    """
    return sent_tokenize(text)

def chunk_text(text, max_words=100):
    """
    Split text into chunks of max_words words for transformer processing.
    """
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunk = ' '.join(words[i:i+max_words])
        chunks.append(chunk)
    return chunks
