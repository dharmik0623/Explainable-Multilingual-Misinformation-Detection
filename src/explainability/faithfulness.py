"""Model-agnostic faithfulness and evaluation metrics for multilingual token explanations."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence
import numpy as np

from src.data.normalizer import tokenize_multilingual


def deletion_drop(
    predict_proba_fn: Callable[[Sequence[str]], np.ndarray],
    text: str,
    ranked_tokens: Sequence[str],
    top_k: int = 3,
    target_class_idx: int | None = None,
) -> float:
    """Confidence drop after deleting the highest-ranked explanation tokens.

    `predict_proba_fn` must return per-class probabilities for a list of texts.
    Larger positive drops indicate that the deleted tokens were truly salient
    to the model's prediction (faithfulness / comprehensiveness).
    """
    orig_probs = predict_proba_fn([text])[0]
    if target_class_idx is None:
        target_class_idx = int(np.argmax(orig_probs))
    orig_confidence = float(orig_probs[target_class_idx])

    tokens = tokenize_multilingual(text)
    removed = set(ranked_tokens[:top_k])
    perturbed_tokens = [tok for tok in tokens if tok not in removed]

    if not perturbed_tokens:
        perturbed_text = ""
    else:
        perturbed_text = " ".join(perturbed_tokens)

    perturbed_probs = predict_proba_fn([perturbed_text])[0]
    perturbed_confidence = float(perturbed_probs[target_class_idx])

    return float(orig_confidence - perturbed_confidence)


def sufficiency_retention(
    predict_proba_fn: Callable[[Sequence[str]], np.ndarray],
    text: str,
    ranked_tokens: Sequence[str],
    top_k: int = 3,
    target_class_idx: int | None = None,
) -> float:
    """Confidence retained when ONLY the top-k ranked tokens are passed to the model.

    High sufficiency indicates that the extracted explanation tokens alone are
    sufficient for the model to arrive at the same prediction.
    """
    orig_probs = predict_proba_fn([text])[0]
    if target_class_idx is None:
        target_class_idx = int(np.argmax(orig_probs))
    orig_confidence = float(orig_probs[target_class_idx])

    tokens = tokenize_multilingual(text)
    kept_set = set(ranked_tokens[:top_k])
    sufficient_tokens = [tok for tok in tokens if tok in kept_set]

    if not sufficient_tokens:
        return 0.0

    sufficient_text = " ".join(sufficient_tokens)
    sufficient_probs = predict_proba_fn([sufficient_text])[0]
    sufficient_confidence = float(sufficient_probs[target_class_idx])

    return float(sufficient_confidence / max(orig_confidence, 1e-6))


def evaluate_faithfulness(
    predict_proba_fn: Callable[[Sequence[str]], np.ndarray],
    text: str,
    ranked_tokens: Sequence[str],
    k_list: Sequence[int] = (1, 3, 5),
) -> Dict[str, float]:
    """Compute comprehensiveness deletion drop and sufficiency across multiple top-k thresholds."""
    results: Dict[str, float] = {}
    for k in k_list:
        results[f"deletion_drop_top_{k}"] = round(
            deletion_drop(predict_proba_fn, text, ranked_tokens, top_k=k), 4
        )
        results[f"sufficiency_top_{k}"] = round(
            sufficiency_retention(predict_proba_fn, text, ranked_tokens, top_k=k), 4
        )
    return results
