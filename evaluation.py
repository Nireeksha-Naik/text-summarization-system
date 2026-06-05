"""
Evaluation utilities for generated summaries.
Provides ROUGE scores and a simple coherence heuristic.
"""

import re
import math
from collections import Counter


# ── ROUGE (no external deps) ──────────────────────────────────────────────────

def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _tokenize(text: str) -> list[str]:
    return re.findall(r'\b[a-z]+\b', text.lower())


def rouge_n(hypothesis: str, reference: str, n: int = 1) -> dict[str, float]:
    """Compute ROUGE-N precision, recall, and F1."""
    hyp_tokens = _tokenize(hypothesis)
    ref_tokens = _tokenize(reference)

    hyp_ngrams = _ngrams(hyp_tokens, n)
    ref_ngrams = _ngrams(ref_tokens, n)

    overlap = sum((hyp_ngrams & ref_ngrams).values())
    precision = overlap / max(sum(hyp_ngrams.values()), 1)
    recall    = overlap / max(sum(ref_ngrams.values()), 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def rouge_l(hypothesis: str, reference: str) -> dict[str, float]:
    """Compute ROUGE-L (longest common subsequence) F1."""
    hyp = _tokenize(hypothesis)
    ref = _tokenize(reference)

    # LCS via DP
    m, n = len(hyp), len(ref)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i-1][j-1] + 1 if hyp[i-1] == ref[j-1] else max(dp[i-1][j], dp[i][j-1])

    lcs = dp[m][n]
    precision = lcs / max(m, 1)
    recall    = lcs / max(n, 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def compute_rouge(hypothesis: str, reference: str) -> dict:
    """Return ROUGE-1, ROUGE-2, and ROUGE-L scores."""
    return {
        "rouge_1": rouge_n(hypothesis, reference, n=1),
        "rouge_2": rouge_n(hypothesis, reference, n=2),
        "rouge_l": rouge_l(hypothesis, reference),
    }


# ── Coherence heuristics ──────────────────────────────────────────────────────

def coherence_score(summary: str) -> dict:
    """
    Simple rule-based coherence metrics (no model required):
    - avg_sentence_length   : prefer 10–30 words
    - lexical_diversity     : unique tokens / total tokens
    - connectivity_ratio    : fraction of sentences starting with a connective
    """
    sentences = re.split(r'(?<=[.!?])\s+', summary.strip())
    sentences = [s for s in sentences if s]

    if not sentences:
        return {"avg_sentence_length": 0, "lexical_diversity": 0, "connectivity_ratio": 0, "overall": 0}

    # avg sentence length
    lengths = [len(s.split()) for s in sentences]
    avg_len = sum(lengths) / len(lengths)
    len_score = 1.0 - abs(avg_len - 20) / 30   # peaks at 20 words
    len_score = max(0.0, min(1.0, len_score))

    # lexical diversity
    all_words = _tokenize(summary)
    diversity = len(set(all_words)) / max(len(all_words), 1)

    # connectivity (discourse markers)
    connectives = {
        "however", "therefore", "furthermore", "moreover", "consequently",
        "additionally", "although", "while", "since", "because", "thus",
        "hence", "nevertheless", "meanwhile", "finally", "also",
    }
    first_words = {s.split()[0].lower() for s in sentences if s.split()}
    connectivity = len(first_words & connectives) / max(len(sentences), 1)

    overall = round((len_score * 0.4 + diversity * 0.4 + min(connectivity * 2, 1) * 0.2), 4)

    return {
        "avg_sentence_length": round(avg_len, 2),
        "lexical_diversity": round(diversity, 4),
        "connectivity_ratio": round(connectivity, 4),
        "overall": overall,
    }


# ── Compression ratio ─────────────────────────────────────────────────────────

def compression_ratio(original: str, summary: str) -> float:
    orig_words = len(original.split())
    summ_words = len(summary.split())
    return round(summ_words / max(orig_words, 1), 4)


# ── All-in-one evaluator ──────────────────────────────────────────────────────

def evaluate_summary(
    summary: str,
    original: str,
    reference: str | None = None,
) -> dict:
    """
    Parameters
    ----------
    summary   : generated summary to evaluate
    original  : source document
    reference : optional human-written reference summary for ROUGE
    """
    report: dict = {
        "compression_ratio": compression_ratio(original, summary),
        "word_count": len(summary.split()),
        "coherence": coherence_score(summary),
    }

    if reference:
        report["rouge"] = compute_rouge(summary, reference)
    else:
        # self-ROUGE against original (proxy when no reference)
        report["rouge_vs_source"] = compute_rouge(summary, original)

    return report
