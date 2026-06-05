"""
Text preprocessing utilities used by the summarization pipeline.
"""

import re
import unicodedata


def clean_text(text: str) -> str:
    """
    General-purpose text cleaner:
    - Normalize unicode (NFKC)
    - Strip HTML tags
    - Collapse excessive whitespace / newlines
    - Remove non-printable characters
    """
    # unicode normalisation
    text = unicodedata.normalize("NFKC", text)
    # strip HTML
    text = re.sub(r'<[^>]+>', ' ', text)
    # remove non-printable chars except whitespace
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)
    # collapse multiple spaces / tabs
    text = re.sub(r'[ \t]+', ' ', text)
    # collapse multiple newlines into one
    text = re.sub(r'\n{2,}', '\n', text)

    return text.strip()


def remove_boilerplate(text: str) -> str:
    """
    Strip common document boilerplate patterns:
    page numbers, headers, footers, copyright notices, etc.
    """
    patterns = [
        r'Page\s+\d+\s+of\s+\d+',           # "Page 1 of 5"
        r'^\s*\d+\s*$',                       # lone line numbers
        r'©.*?\d{4}',                          # copyright lines
        r'All rights reserved\.?',
        r'Confidential.*?(?:\n|$)',
        r'DRAFT',
    ]
    for pat in patterns:
        text = re.sub(pat, '', text, flags=re.IGNORECASE | re.MULTILINE)
    return re.sub(r'\n{2,}', '\n', text).strip()


def split_into_chunks(text: str, max_words: int = 800) -> list[str]:
    """
    Split a long document into overlapping chunks of at most `max_words` words.
    Used to feed large texts to models with a token limit.
    Overlap of 50 words helps preserve context across chunk boundaries.
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]

    overlap = 50
    step = max_words - overlap
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return chunks


def preprocess(text: str, remove_boiler: bool = True) -> str:
    """Full preprocessing pipeline: clean → optional boilerplate removal."""
    text = clean_text(text)
    if remove_boiler:
        text = remove_boilerplate(text)
    return text
