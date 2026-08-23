"""Production-Grade Multilingual Translation Engine with Neural Online & Offline Dictionary Dual-Layers.

Supports arbitrary vocabulary, everyday phrases, and complex sentences between English, German, Hindi, and Telugu.
Backward compatible with legacy imports and upgraded with the full MultilingualTranslator pipeline.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.data.normalizer import normalize_text
from src.features.slang_lexicons import match_slang_in_text
from src.translation.lang_detector import detect_language, detect_language_with_confidence
from src.translation.translator import OFFLINE_LEXICON, GLOBAL_TRANSLATOR, MultilingualTranslator, get_translator

# In-memory LRU translation cache alias for backward compatibility
TRANSLATION_CACHE = GLOBAL_TRANSLATOR.cache._memory_cache
OFFLINE_VOCABULARY = OFFLINE_LEXICON


def query_neural_translation(text: str, src: str, tgt: str) -> Optional[str]:
    """Query neural translation engine with automatic failover."""
    res = GLOBAL_TRANSLATOR.translate(text, source_lang=src, target_lang=tgt)
    return res.get("translated_text")


def offline_rule_based_translation(text: str, src: str, tgt: str) -> str:
    """Offline rule-based dictionary translator fallback."""
    return GLOBAL_TRANSLATOR._offline_rule_translate(text, src, tgt)


def translate_text(text: str, source_lang: Optional[str] = None, target_lang: str = "de") -> Dict[str, Any]:
    """Translate text between English, German, Hindi, and Telugu with automatic neural & offline fallback."""
    clean_text = normalize_text(text, preserve_case=True)
    if not clean_text:
        return {
            "original_text": text,
            "translated_text": "",
            "source_lang": source_lang or "auto",
            "target_lang": target_lang,
            "detected_slang": [],
            "confidence": 1.0,
            "engine": "none",
        }

    src = source_lang if source_lang and source_lang != "auto" else "auto"
    res = GLOBAL_TRANSLATOR.translate(clean_text, source_lang=src, target_lang=target_lang)

    detected_src = res["source_lang"]

    # Slang & Misinformation Detection Check
    slang_matches = match_slang_in_text(clean_text, language=detected_src)

    return {
        "original_text": clean_text,
        "translated_text": res["translated_text"].strip(),
        "source_lang": detected_src,
        "target_lang": target_lang,
        "detected_slang": slang_matches,
        "confidence": res.get("confidence", 0.95),
        "engine": res.get("engine", "neural"),
    }
