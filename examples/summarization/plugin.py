"""Custom metric for summarization: word-overlap F1 (ROUGE-1 style)."""

import re
from collections import Counter


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())


def _word_overlap_f1(reference: str, hypothesis: str) -> float:
    ref_counts = Counter(_tokenize(reference))
    hyp_counts = Counter(_tokenize(hypothesis))
    if not ref_counts or not hyp_counts:
        return 0.0
    common = sum((ref_counts & hyp_counts).values())
    precision = common / sum(hyp_counts.values())
    recall = common / sum(ref_counts.values())
    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def word_overlap_f1(ground_truth: list[str], outputs: list[str]) -> float:
    """Average word-overlap F1 across all examples."""
    if not ground_truth:
        return 0.0
    return sum(_word_overlap_f1(ref, hyp) for ref, hyp in zip(ground_truth, outputs)) / len(ground_truth)


metric = word_overlap_f1
