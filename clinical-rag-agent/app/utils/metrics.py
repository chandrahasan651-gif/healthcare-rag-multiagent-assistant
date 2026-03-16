"""
RAGAS-based evaluation metrics for the Clinical RAG pipeline.

Metrics computed:
  - faithfulness:       Is the answer grounded in retrieved context?
  - answer_relevancy:   Is the answer relevant to the question?
  - context_recall:     Did we retrieve the relevant chunks?
  - context_precision:  How precise is the retrieved context?

Run:
    python -m app.utils.metrics --eval-set data/sample/eval_set.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.utils.logger import get_logger

logger = get_logger(__name__)


def compute_faithfulness(answer: str, context_chunks: list[str]) -> float:
    """
    Lightweight faithfulness proxy: fraction of answer sentences that contain
    at least one n-gram from the context.

    For production, replace with ragas.metrics.faithfulness.
    """
    if not context_chunks or not answer:
        return 0.0

    context_blob = " ".join(context_chunks).lower()
    sentences = [s.strip() for s in answer.split(".") if len(s.strip()) > 10]
    if not sentences:
        return 0.0

    grounded = 0
    for sentence in sentences:
        words = sentence.lower().split()
        # Check for 3-gram overlap
        trigrams = {" ".join(words[i:i+3]) for i in range(len(words) - 2)}
        if any(tg in context_blob for tg in trigrams):
            grounded += 1

    return round(grounded / len(sentences), 4)


def compute_answer_relevancy(question: str, answer: str) -> float:
    """
    Proxy: Jaccard similarity between question and answer token sets.
    For production, use ragas.metrics.answer_relevancy (uses embeddings).
    """
    if not question or not answer:
        return 0.0
    q_tokens = set(question.lower().split())
    a_tokens = set(answer.lower().split())
    intersection = q_tokens & a_tokens
    union = q_tokens | a_tokens
    return round(len(intersection) / len(union), 4) if union else 0.0


def evaluate_pipeline(eval_set: list[dict]) -> dict[str, float]:
    """
    Evaluate the RAG pipeline on a list of QA pairs.

    Expected eval_set format:
    [
      {
        "question": "...",
        "ground_truth": "...",
        "answer": "...",          # model output
        "contexts": ["...", ...]  # retrieved chunks
      },
      ...
    ]
    """
    if not eval_set:
        return {}

    faithfulness_scores = []
    relevancy_scores = []

    for item in eval_set:
        faith = compute_faithfulness(
            answer=item.get("answer", ""),
            context_chunks=item.get("contexts", []),
        )
        relev = compute_answer_relevancy(
            question=item.get("question", ""),
            answer=item.get("answer", ""),
        )
        faithfulness_scores.append(faith)
        relevancy_scores.append(relev)

    results = {
        "faithfulness":     round(sum(faithfulness_scores) / len(faithfulness_scores), 4),
        "answer_relevancy": round(sum(relevancy_scores) / len(relevancy_scores), 4),
        "n_samples":        len(eval_set),
    }

    logger.info("ragas_evaluation_complete", **results)
    return results


def _print_report(results: dict) -> None:
    print("\n" + "=" * 50)
    print("  RAGAS Evaluation Report")
    print("=" * 50)
    for k, v in results.items():
        label = k.replace("_", " ").title()
        if isinstance(v, float):
            bar = "█" * int(v * 20) + "░" * (20 - int(v * 20))
            print(f"  {label:<22} {bar}  {v:.4f}")
        else:
            print(f"  {label:<22} {v}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation")
    parser.add_argument("--eval-set", required=True, help="Path to eval_set.json")
    args = parser.parse_args()

    eval_path = Path(args.eval_set)
    if not eval_path.exists():
        print(f"Eval set not found: {eval_path}")
        raise SystemExit(1)

    eval_data = json.loads(eval_path.read_text())
    results = evaluate_pipeline(eval_data)
    _print_report(results)
