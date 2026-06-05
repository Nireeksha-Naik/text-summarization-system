"""
Text Summarization System
Supports both Extractive (NLTK/spaCy) and Abstractive (HuggingFace) methods.
"""

import re
import math
from collections import Counter
from typing import Literal

# ── Extractive Summarizer (NLTK + spaCy) ──────────────────────────────────────

class ExtractiveSummarizer:
    """
    Scores sentences by TF-IDF-like word frequency, then picks the top-k.
    Falls back to pure NLTK if spaCy is unavailable.
    """

    def __init__(self):
        self.nlp = None
        self._load_spacy()

    def _load_spacy(self):
        try:
            import spacy
            self.nlp = spacy.load("en_core_web_sm")
        except (ImportError, OSError):
            print("[ExtractiveSummarizer] spaCy not available – using NLTK fallback.")

    # ── preprocessing ─────────────────────────────────────────────────────────

    def _tokenize_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        if self.nlp:
            doc = self.nlp(text)
            return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        # NLTK fallback
        import nltk
        nltk.download("punkt", quiet=True)
        from nltk.tokenize import sent_tokenize
        return sent_tokenize(text)

    def _tokenize_words(self, text: str) -> list[str]:
        """Lowercase, strip punctuation, remove stopwords."""
        try:
            import nltk
            nltk.download("stopwords", quiet=True)
            nltk.download("punkt", quiet=True)
            from nltk.corpus import stopwords
            from nltk.tokenize import word_tokenize
            stop_words = set(stopwords.words("english"))
            tokens = word_tokenize(text.lower())
        except ImportError:
            stop_words = {"the", "a", "an", "is", "it", "in", "on", "at", "to",
                          "and", "or", "but", "of", "for", "with", "this", "that"}
            tokens = re.findall(r'\b[a-z]+\b', text.lower())
        return [t for t in tokens if t.isalpha() and t not in stop_words]

    # ── scoring ───────────────────────────────────────────────────────────────

    def _compute_word_frequencies(self, words: list[str]) -> dict[str, float]:
        """Normalised term frequency."""
        freq = Counter(words)
        max_freq = max(freq.values()) if freq else 1
        return {word: count / max_freq for word, count in freq.items()}

    def _score_sentences(
        self, sentences: list[str], word_freq: dict[str, float]
    ) -> dict[int, float]:
        scores: dict[int, float] = {}
        for idx, sentence in enumerate(sentences):
            words = self._tokenize_words(sentence)
            if not words:
                continue
            score = sum(word_freq.get(w, 0) for w in words) / len(words)
            # slight penalty for very short sentences
            if len(words) < 3:
                score *= 0.5
            scores[idx] = score
        return scores

    # ── public API ────────────────────────────────────────────────────────────

    def summarize(
        self,
        text: str,
        num_sentences: int = 3,
        ratio: float | None = None,
    ) -> dict:
        """
        Parameters
        ----------
        text          : input document
        num_sentences : number of sentences to keep (ignored when ratio is set)
        ratio         : 0–1, fraction of sentences to keep
        """
        sentences = self._tokenize_sentences(text)
        if not sentences:
            return {"summary": "", "sentences_used": 0, "total_sentences": 0}

        if ratio is not None:
            num_sentences = max(1, math.ceil(len(sentences) * ratio))

        num_sentences = min(num_sentences, len(sentences))

        all_words = self._tokenize_words(text)
        word_freq = self._compute_word_frequencies(all_words)
        scores = self._score_sentences(sentences, word_freq)

        # pick top-k by score, then re-order by original position
        top_indices = sorted(
            sorted(scores, key=scores.get, reverse=True)[:num_sentences]
        )
        summary = " ".join(sentences[i] for i in top_indices)

        return {
            "summary": summary,
            "method": "extractive",
            "sentences_used": num_sentences,
            "total_sentences": len(sentences),
            "sentence_scores": {sentences[i]: round(scores[i], 4) for i in top_indices},
        }


# ── Abstractive Summarizer (HuggingFace Transformers) ─────────────────────────

class AbstractiveSummarizer:
    """
    Wraps HuggingFace's facebook/bart-large-cnn (or any seq2seq summarisation
    checkpoint) via the `transformers` pipeline API.
    """

    DEFAULT_MODEL = "facebook/bart-large-cnn"

    def __init__(self, model_name: str = DEFAULT_MODEL, device: int = -1):
        """
        Parameters
        ----------
        model_name : any HuggingFace summarization model
        device     : -1 = CPU, 0+ = GPU index
        """
        self.model_name = model_name
        self.device = device
        self.pipeline = None

    def _load(self):
        if self.pipeline is not None:
            return
        try:
            from transformers import pipeline
            print(f"[AbstractiveSummarizer] Loading model '{self.model_name}' …")
            self.pipeline = pipeline(
                "summarization",
                model=self.model_name,
                device=self.device,
            )
            print("[AbstractiveSummarizer] Model loaded.")
        except ImportError:
            raise ImportError(
                "Install transformers and torch:\n"
                "  pip install transformers torch"
            )

    def summarize(
        self,
        text: str,
        max_length: int = 150,
        min_length: int = 40,
        do_sample: bool = False,
    ) -> dict:
        """
        Parameters
        ----------
        text       : input document (≤ ~1024 tokens for BART)
        max_length : max tokens in generated summary
        min_length : min tokens in generated summary
        do_sample  : True = nucleus sampling, False = beam search
        """
        self._load()

        # BART has a ~1024 token limit; truncate input words as a rough guard
        words = text.split()
        if len(words) > 900:
            text = " ".join(words[:900])
            truncated = True
        else:
            truncated = False

        result = self.pipeline(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=do_sample,
        )
        summary = result[0]["summary_text"]

        return {
            "summary": summary,
            "method": "abstractive",
            "model": self.model_name,
            "input_truncated": truncated,
            "max_length": max_length,
            "min_length": min_length,
        }


# ── Unified interface ─────────────────────────────────────────────────────────

class TextSummarizer:
    """
    High-level wrapper that exposes both methods through a single `.summarize()` call.
    """

    def __init__(self, abstractive_model: str = AbstractiveSummarizer.DEFAULT_MODEL):
        self._extractive = ExtractiveSummarizer()
        self._abstractive = AbstractiveSummarizer(model_name=abstractive_model)

    def summarize(
        self,
        text: str,
        method: Literal["extractive", "abstractive", "both"] = "both",
        # extractive kwargs
        num_sentences: int = 3,
        ratio: float | None = None,
        # abstractive kwargs
        max_length: int = 150,
        min_length: int = 40,
    ) -> dict:
        """
        Parameters
        ----------
        text          : document to summarise
        method        : 'extractive' | 'abstractive' | 'both'
        num_sentences : (extractive) sentences to keep
        ratio         : (extractive) fraction of sentences to keep
        max_length    : (abstractive) max output tokens
        min_length    : (abstractive) min output tokens
        """
        results = {}

        if method in ("extractive", "both"):
            results["extractive"] = self._extractive.summarize(
                text, num_sentences=num_sentences, ratio=ratio
            )

        if method in ("abstractive", "both"):
            results["abstractive"] = self._abstractive.summarize(
                text, max_length=max_length, min_length=min_length
            )

        return results
