"""
demo.py — Run the full pipeline on a sample text and print results.

Run:
    python demo.py
"""

from preprocessing import preprocess
from summarizer import ExtractiveSummarizer
from evaluation import evaluate_summary, compute_rouge

SAMPLE_TEXT = """
Artificial intelligence (AI) is rapidly transforming industries worldwide.
From healthcare to finance, AI-powered systems are improving efficiency,
accuracy, and decision-making. In medicine, machine learning models can
detect diseases from medical images with accuracy rivalling that of
experienced clinicians. In finance, algorithmic trading systems process
market data in microseconds, identifying opportunities that human traders
would miss. Natural language processing has enabled virtual assistants
that understand and respond to complex queries in multiple languages.

However, this rapid advancement also raises important ethical concerns.
Questions about bias in AI algorithms, data privacy, and the displacement
of human workers have sparked global debates. AI systems trained on
biased datasets can perpetuate and even amplify existing social inequalities.
Privacy advocates warn that widespread data collection for AI training
poses significant risks to individual rights. Meanwhile, economists study
how automation may restructure labour markets, potentially creating new
job categories while eliminating others.

Governments and international organisations are developing regulatory
frameworks to ensure AI development remains safe and beneficial. The
European Union has proposed comprehensive AI legislation that categorises
systems by risk level and mandates transparency for high-stakes applications.
In the United States, federal agencies are issuing guidance on AI use in
areas such as hiring, lending, and healthcare. Researchers at universities
and think tanks are working on AI alignment — ensuring that advanced AI
systems pursue goals that align with human values.

The future of AI depends on collaboration between technologists, ethicists,
policymakers, and the public. Responsible innovation requires not only
advancing technical capabilities but also building trust, ensuring fairness,
and distributing benefits broadly across society.
"""

def main():
    print("=" * 60)
    print("  TEXT SUMMARIZATION DEMO")
    print("=" * 60)

    # 1. Preprocess
    text = preprocess(SAMPLE_TEXT)
    print(f"\n[Input] {len(text.split())} words, {len(text)} characters\n")

    # 2. Extractive summarisation
    ext = ExtractiveSummarizer()
    ext_result = ext.summarize(text, num_sentences=3)

    print("─" * 60)
    print("EXTRACTIVE SUMMARY (top 3 sentences)")
    print("─" * 60)
    print(ext_result["summary"])
    print(f"\nSentences: {ext_result['sentences_used']} / {ext_result['total_sentences']}")
    print("\nTop sentence scores:")
    for sent, score in ext_result["sentence_scores"].items():
        preview = sent[:70] + "…" if len(sent) > 70 else sent
        print(f"  {score:.4f}  {preview}")

    # 3. Evaluation
    print("\n─" * 30 + " Evaluation " + "─" * 18)
    ev = evaluate_summary(ext_result["summary"], text)
    print(f"  Compression ratio : {ev['compression_ratio']}")
    print(f"  Word count        : {ev['word_count']}")
    print(f"  Coherence overall : {ev['coherence']['overall']}")
    print(f"  Lexical diversity : {ev['coherence']['lexical_diversity']}")

    # 4. Abstractive (only if transformers is installed)
    print("\n─" * 60)
    print("ABSTRACTIVE SUMMARY")
    print("─" * 60)
    try:
        from summarizer import AbstractiveSummarizer
        abs_summ = AbstractiveSummarizer()
        abs_result = abs_summ.summarize(text, max_length=130, min_length=40)
        print(abs_result["summary"])
        print(f"\nModel: {abs_result['model']}")
        ev2 = evaluate_summary(abs_result["summary"], text)
        print(f"Compression ratio : {ev2['compression_ratio']}")
        print(f"Coherence overall : {ev2['coherence']['overall']}")
    except ImportError:
        print("  transformers not installed — skipping abstractive demo.")
        print("  Install with:  pip install transformers torch")

    print("\n" + "=" * 60)
    print("  Done.")
    print("=" * 60)


if __name__ == "__main__":
    main()
