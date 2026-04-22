"""Custom components for multilabel content moderation classification."""

import json

from pydantic import BaseModel, ValidationError


class UnsafeClassification(BaseModel):
    binary: int
    hateful: int
    insults: int
    sexual: int
    physical_violence: int
    self_harm: int
    all_other_misconduct: int


output_model = UnsafeClassification


def multilabel_accuracy(ground_truth: list[str], outputs: list[UnsafeClassification]) -> float:
    """Exact-match accuracy across all label fields."""
    if not ground_truth:
        return 0.0
    correct = 0
    for gt, out in zip(ground_truth, outputs):
        try:
            gt_obj = UnsafeClassification.model_validate(json.loads(gt))
        except (json.JSONDecodeError, TypeError, ValidationError):
            continue
        if gt_obj == out:
            correct += 1
    return correct / len(ground_truth)


metric = multilabel_accuracy


def error_detector(output: UnsafeClassification, label: str) -> bool:
    try:
        label_obj = UnsafeClassification.model_validate(json.loads(label))
    except (json.JSONDecodeError, TypeError, ValidationError):
        return True
    return output != label_obj
