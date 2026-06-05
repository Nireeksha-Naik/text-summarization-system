"""
Unit tests for the Text Summarization System.

Run with:
    python -m pytest tests.py -v
"""

import pytest
from preprocessing import clean_text, remove_boilerplate, split_into_chunks, preprocess
from summarizer import ExtractiveSummarizer
from evaluation import rouge_n, rouge_l, coherence_score, compression_ratio, evaluate_summary


# ── Preprocessing ─────────────────────────────────────────────────────────────

class TestPreprocessing:

    def test_clean_html(self):
        result = clean_text("<p>Hello <b>world</b></p>")
        assert "<" not in result
        assert "Hello" in result

    def test_clean_collapses_whitespace(self):
        result = clean_text("Hello    world")
        assert "  " not in result

    def test_remove_page_numbers(self):
        text = "Some content.\nPage 1 of 5\nMore content."
        result = remove_boilerplate(text)
        assert "Page 1 of 5" not in result
        assert "Some content" in result

    def test_split_chunks_short_text(self):
        text = "Short text."
        chunks = split_into_chunks(text, max_words=100)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_split_chunks_long_text(self):
        text = " ".join(["word"] * 1000)
        chunks = split_into_chunks(text, max_words=200)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.split()) <= 200

    def test_preprocess_pipeline(self):
        text = "  <p>Hello   world</p>\n\n"
        result = preprocess(text)
        assert result == "Hello world"


# ── Extractive Summarizer ─────────────────────────────────────────────────────

SAMPLE = (
    "Machine learning is a subset of artificial intelligence. "
    "It enables systems to learn from data without explicit programming. "
    "Deep learning uses neural networks with many layers. "
    "These models achieve state-of-the-art results in many tasks. "
    "Natural language processing allows computers to understand human text. "
    "Applications include translation, sentiment analysis, and chatbots."
)

class TestExtractiveSummarizer:

    def setup_method(self):
        self.summ = ExtractiveSummarizer()

    def test_returns_correct_sentence_count(self):
        result = self.summ.summarize(SAMPLE, num_sentences=2)
        sentences = [s.strip() for s in result["summary"].split(".") if s.strip()]
        # at least 2 content sentences
        assert result["sentences_used"] == 2

    def test_ratio_mode(self):
        result = self.summ.summarize(SAMPLE, ratio=0.5)
        assert result["sentences_used"] >= 1

    def test_output_keys(self):
        result = self.summ.summarize(SAMPLE)
        assert "summary" in result
        assert "sentences_used" in result
        assert "total_sentences" in result
        assert "sentence_scores" in result

    def test_empty_text(self):
        result = self.summ.summarize("")
        assert result["summary"] == ""

    def test_single_sentence(self):
        result = self.summ.summarize("Only one sentence here.", num_sentences=3)
        assert result["sentences_used"] == 1

    def test_summary_not_empty(self):
        result = self.summ.summarize(SAMPLE)
        assert len(result["summary"]) > 0


# ── Evaluation ────────────────────────────────────────────────────────────────

class TestEvaluation:

    def test_rouge1_identical(self):
        r = rouge_n("hello world", "hello world", n=1)
        assert r["f1"] == 1.0

    def test_rouge1_no_overlap(self):
        r = rouge_n("alpha beta", "gamma delta", n=1)
        assert r["f1"] == 0.0

    def test_rouge_l_partial(self):
        r = rouge_l("the cat sat", "the dog sat")
        assert 0 < r["f1"] < 1.0

    def test_compression_ratio(self):
        original = " ".join(["word"] * 100)
        summary  = " ".join(["word"] * 20)
        assert compression_ratio(original, summary) == pytest.approx(0.2)

    def test_coherence_score_keys(self):
        scores = coherence_score("This is a sentence. Another sentence follows.")
        assert "avg_sentence_length" in scores
        assert "lexical_diversity" in scores
        assert "overall" in scores

    def test_coherence_empty(self):
        scores = coherence_score("")
        assert scores["overall"] == 0

    def test_evaluate_summary_no_reference(self):
        report = evaluate_summary("Short summary.", SAMPLE)
        assert "compression_ratio" in report
        assert "coherence" in report
        assert "rouge_vs_source" in report

    def test_evaluate_summary_with_reference(self):
        ref = "Machine learning enables computers to learn."
        report = evaluate_summary("ML is an AI subset.", SAMPLE, reference=ref)
        assert "rouge" in report
        assert "rouge_vs_source" not in report
