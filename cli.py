#!/usr/bin/env python3
"""
Command-line interface for the Text Summarization System.

Usage examples
--------------
# Summarize a string directly
python cli.py --text "Your long text here..." --method both

# Summarize from a file
python cli.py --file article.txt --method extractive --sentences 5

# Abstractive with custom length
python cli.py --file article.txt --method abstractive --max-length 200

# Evaluate against a reference summary
python cli.py --file article.txt --reference ref.txt --method both
"""

import argparse
import json
import sys
from pathlib import Path

from preprocessing import preprocess
from summarizer import TextSummarizer
from evaluation import evaluate_summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Text Summarization System — Extractive + Abstractive",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # input
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", type=str, help="Raw text to summarize")
    src.add_argument("--file", type=Path, help="Path to a .txt file to summarize")

    # method
    p.add_argument(
        "--method",
        choices=["extractive", "abstractive", "both"],
        default="both",
        help="Summarization method (default: both)",
    )

    # extractive
    p.add_argument("--sentences", type=int, default=3, help="Number of sentences (extractive)")
    p.add_argument("--ratio", type=float, default=None, help="Sentence ratio 0-1 (extractive, overrides --sentences)")

    # abstractive
    p.add_argument("--max-length", type=int, default=150, help="Max tokens in abstractive summary")
    p.add_argument("--min-length", type=int, default=40,  help="Min tokens in abstractive summary")
    p.add_argument("--model", type=str, default="facebook/bart-large-cnn", help="HuggingFace model name")

    # evaluation
    p.add_argument("--reference", type=Path, default=None, help="Optional reference summary file for ROUGE")
    p.add_argument("--no-eval",   action="store_true", help="Skip evaluation step")

    # output
    p.add_argument("--json", action="store_true", help="Output results as JSON")

    return p


def load_text(args) -> str:
    if args.text:
        return args.text
    path: Path = args.file
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)
    return path.read_text(encoding="utf-8")


def print_result(results: dict, eval_reports: dict, as_json: bool):
    if as_json:
        output = {"summaries": results, "evaluations": eval_reports}
        print(json.dumps(output, indent=2))
        return

    sep = "─" * 60

    for method, data in results.items():
        print(f"\n{'═' * 60}")
        print(f"  {method.upper()} SUMMARY")
        print(f"{'═' * 60}")
        print(data["summary"])

        if method == "extractive":
            print(f"\n  Sentences used : {data['sentences_used']} / {data['total_sentences']}")
        elif method == "abstractive":
            print(f"\n  Model          : {data['model']}")
            if data.get("input_truncated"):
                print("  ⚠  Input was truncated to 900 words.")

        if method in eval_reports:
            ev = eval_reports[method]
            print(f"\n  ── Evaluation {sep[14:]}")
            print(f"  Compression ratio : {ev['compression_ratio']}")
            print(f"  Word count        : {ev['word_count']}")

            coh = ev["coherence"]
            print(f"  Coherence overall : {coh['overall']}")
            print(f"    avg sent length : {coh['avg_sentence_length']}")
            print(f"    lexical diversity: {coh['lexical_diversity']}")

            if "rouge" in ev:
                r = ev["rouge"]
                print(f"  ROUGE-1 F1        : {r['rouge_1']['f1']}")
                print(f"  ROUGE-2 F1        : {r['rouge_2']['f1']}")
                print(f"  ROUGE-L F1        : {r['rouge_l']['f1']}")
            elif "rouge_vs_source" in ev:
                r = ev["rouge_vs_source"]
                print(f"  ROUGE-1 F1 (vs src): {r['rouge_1']['f1']}")
                print(f"  ROUGE-L F1 (vs src): {r['rouge_l']['f1']}")

    print()


def main():
    parser = build_parser()
    args = parser.parse_args()

    # load & preprocess
    raw_text = load_text(args)
    text = preprocess(raw_text)

    if not text.strip():
        print("Error: input text is empty after preprocessing.", file=sys.stderr)
        sys.exit(1)

    reference_text = None
    if args.reference:
        reference_text = args.reference.read_text(encoding="utf-8").strip()

    # summarize
    summarizer = TextSummarizer(abstractive_model=args.model)
    results = summarizer.summarize(
        text,
        method=args.method,
        num_sentences=args.sentences,
        ratio=args.ratio,
        max_length=args.max_length,
        min_length=args.min_length,
    )

    # evaluate
    eval_reports = {}
    if not args.no_eval:
        for method, data in results.items():
            eval_reports[method] = evaluate_summary(
                summary=data["summary"],
                original=text,
                reference=reference_text,
            )

    print_result(results, eval_reports, as_json=args.json)


if __name__ == "__main__":
    main()
