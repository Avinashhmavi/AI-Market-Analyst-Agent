import re
from typing import List


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split text into chunks with overlap.
    
    Args:
        text: Input text to chunk
        chunk_size: Target chunk size in tokens (approximate)
        overlap: Number of tokens to overlap between chunks
    
    Returns:
        List of text chunks
    """
    # Simple token approximation: split by whitespace
    words = text.split()
    chunks = []
    
    i = 0
    while i < len(words):
        # Take chunk_size words
        chunk_words = words[i:i + chunk_size]
        chunk = ' '.join(chunk_words)
        chunks.append(chunk)
        
        # Move forward by (chunk_size - overlap) to create overlap
        i += chunk_size - overlap
        
        # Break if we've processed all text
        if i >= len(words):
            break
    
    return chunks


def clean_text(text: str) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Raw text to clean
    
    Returns:
        Cleaned text
    """
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove leading/trailing whitespace
    text = text.strip()
    return text


def estimate_tokens(text: str) -> int:
    """
    Estimate number of tokens in text (rough approximation).
    
    Args:
        text: Input text
    
    Returns:
        Estimated token count
    """
    # Rough approximation: 1 token ≈ 0.75 words
    words = len(text.split())
    return int(words / 0.75)

