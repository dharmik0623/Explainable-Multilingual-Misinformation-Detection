"""Bilingual Explainability Engine: Token Attributions on Translated & Original Text with Alignment.

Implements cross-lingual explanation mapping, dual heatmaps, and faithfulness metrics (Deletion Drop & Sufficiency).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.data.normalizer import normalize_text, tokenize_multilingual
from src.explainability.faithfulness import deletion_drop, evaluate_faithfulness
from src.features.slang_lexicons import match_slang_in_text
from src.features.translator import lookup_token_meaning
from src.translation.lang_detector import detect_language
from src.translation.translator import GLOBAL_TRANSLATOR


class BilingualExplainer:
    """Explains multilingual misinformation predictions across original and English-translated texts."""

    def __init__(self, base_explainer: Any) -> None:
        self.base_explainer = base_explainer
        self.translator = GLOBAL_TRANSLATOR

    def _align_tokens(self, original_tokens: List[str], translated_tokens: List[str]) -> List[Tuple[int, int]]:
        """Compute approximate token index alignments between original and translated text."""
        alignments = []
        n_orig = len(original_tokens)
        n_trans = len(translated_tokens)

        if n_orig == 0 or n_trans == 0:
            return []

        # Ratio-based monotonic alignment with fallback
        for orig_idx in range(n_orig):
            trans_idx = int(round((orig_idx / max(n_orig - 1, 1)) * (n_trans - 1)))
            trans_idx = min(max(trans_idx, 0), n_trans - 1)
            alignments.append((orig_idx, trans_idx))

        return alignments

    def explain_bilingual(
        self,
        original_text: str,
        source_lang: Optional[str] = None,
        translate_to_english: bool = True,
    ) -> Dict[str, Any]:
        """Generate comprehensive bilingual explanation with dual attributions and faithfulness metrics."""
        norm_orig = normalize_text(original_text, preserve_case=True)
        src = source_lang if source_lang and source_lang != "auto" else detect_language(norm_orig)

        # 1. Base explanation on original text
        orig_explanation = self.base_explainer.explain(norm_orig, language=src)

        # If already English or translation disabled
        if src == "en" or not translate_to_english:
            return {
                "original_text": norm_orig,
                "translated_text": norm_orig,
                "source_lang": src,
                "target_lang": "en",
                "translation_confidence": 1.0,
                "translation_engine": "identity",
                "is_translated": False,
                "original_explanation": orig_explanation,
                "translated_explanation": orig_explanation,
                "label": orig_explanation["label"],
                "confidence": orig_explanation["confidence"],
                "misinformation_risk_score": orig_explanation["misinformation_risk_score"],
                "summary": orig_explanation["summary"],
                "slang_matches": orig_explanation["slang_matches"],
                "faithfulness": orig_explanation["faithfulness"],
            }

        # 2. Perform translation to English
        trans_res = self.translator.translate(norm_orig, source_lang=src, target_lang="en")
        translated_text = trans_res.get("translated_text", norm_orig).strip()
        trans_conf = trans_res.get("confidence", 0.95)
        trans_engine = trans_res.get("engine", "neural")

        # 3. Generate explanation on translated English text
        trans_explanation = self.base_explainer.explain(translated_text, language="en")

        # 4. Token alignment
        orig_tokens = [t["token"] for t in orig_explanation.get("token_attributions", [])]
        trans_tokens = [t["token"] for t in trans_explanation.get("token_attributions", [])]
        alignments = self._align_tokens(orig_tokens, trans_tokens)

        # Map translated salience to original tokens
        mapped_attributions = []
        for orig_idx, t in enumerate(orig_explanation.get("token_attributions", [])):
            matched_trans_idx = next((tgt for src_i, tgt in alignments if src_i == orig_idx), None)
            trans_token = trans_tokens[matched_trans_idx] if matched_trans_idx is not None and matched_trans_idx < len(trans_tokens) else ""
            mapped_attributions.append({
                **t,
                "aligned_english_token": trans_token,
            })

        # Calculate Sufficiency Metric on translated text (Suff = Confidence on top-k tokens)
        suff_score = 0.0
        if trans_tokens:
            top_3_trans = [t["token"] for t in sorted(trans_explanation.get("token_attributions", []), key=lambda x: abs(x["attribution"]), reverse=True)[:3]]
            top_subset = " ".join(top_3_trans)
            if top_subset.strip():
                top_prob = self.base_explainer.predict_proba([top_subset])[0]
                suff_score = float(top_prob[self.base_explainer.misinfo_idx if orig_explanation["label"] == "misinformation" else self.base_explainer.reliable_idx])

        faithfulness_combined = {
            **orig_explanation.get("faithfulness", {}),
            "translated_deletion_drop_top_3": trans_explanation.get("faithfulness", {}).get("deletion_drop_top_3", 0.0),
            "translated_sufficiency_top_3": round(suff_score, 4),
        }

        return {
            "original_text": norm_orig,
            "translated_text": translated_text,
            "source_lang": src,
            "target_lang": "en",
            "translation_confidence": trans_conf,
            "translation_engine": trans_engine,
            "is_translated": True,
            "original_explanation": {
                **orig_explanation,
                "token_attributions": mapped_attributions,
            },
            "translated_explanation": trans_explanation,
            "label": orig_explanation["label"],
            "confidence": orig_explanation["confidence"],
            "misinformation_risk_score": orig_explanation["misinformation_risk_score"],
            "summary": orig_explanation["summary"],
            "slang_matches": orig_explanation["slang_matches"],
            "faithfulness": faithfulness_combined,
        }
