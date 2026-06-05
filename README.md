# Text Summarization System

A complete Python pipeline for summarizing long documents using both
**Extractive** (NLTK + spaCy) and **Abstractive** (HuggingFace Transformers) methods,
with built-in evaluation via ROUGE scores and coherence metrics.

---

## Project Structure

```
text_summarizer/
├── summarizer.py      # Core: ExtractiveSummarizer, AbstractiveSummarizer, TextSummarizer
├── preprocessing.py   # Text cleaning, boilerplate removal, chunking
├── evaluation.py      # ROUGE-1/2/L, coherence score, compression ratio
├── cli.py             # Command-line interface
├── demo.py            # Quick demo script
├── tests.py           # Pytest unit tests
└── requirements.txt
```

---

## Setup

```bash
# 1. Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download NLTK data (first run only)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

---

## Quick Start

### Python API

```python
from preprocessing import preprocess
from summarizer import TextSummarizer
from evaluation import evaluate_summary

text = open("article.txt").read()
text = preprocess(text)

summarizer = TextSummarizer()

# Both methods at once
results = summarizer.summarize(text, method="both", num_sentences=3, max_length=150)

print(results["extractive"]["summary"])
print(results["abstractive"]["summary"])

# Evaluate
report = evaluate_summary(results["extractive"]["summary"], text)
print(report)
```

### Extractive Only

```python
from summarizer import ExtractiveSummarizer

ext = ExtractiveSummarizer()
result = ext.summarize(text, num_sentences=4)
print(result["summary"])
```

### Abstractive Only

```python
from summarizer import AbstractiveSummarizer

abs_summ = AbstractiveSummarizer(model_name="facebook/bart-large-cnn")
result = abs_summ.summarize(text, max_length=200, min_length=50)
print(result["summary"])
```

---

## CLI Usage

```bash
# Summarize a file (both methods)
python cli.py --file article.txt --method both

# Extractive: keep 5 sentences
python cli.py --file article.txt --method extractive --sentences 5

# Abstractive: custom output length
python cli.py --file article.txt --method abstractive --max-length 200

# Evaluate against a reference summary
python cli.py --file article.txt --reference ref.txt --method both

# Output as JSON
python cli.py --file article.txt --method both --json
```

---

## Run Demo

```bash
python demo.py
```

---

## Run Tests

```bash
pytest tests.py -v
```

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| ROUGE-1 | Unigram overlap with reference |
| ROUGE-2 | Bigram overlap with reference |
| ROUGE-L | Longest common subsequence |
| Coherence | Avg sentence length, lexical diversity, discourse markers |
| Compression ratio | Summary length / original length |

---

## Supported HuggingFace Models

| Model | Notes |
|-------|-------|
| `facebook/bart-large-cnn` | Default; best general-purpose quality |
| `sshleifer/distilbart-cnn-12-6` | Faster, smaller |
| `google/pegasus-xsum` | Concise, news-style summaries |
| `t5-small` | Lightweight; good for short texts |
