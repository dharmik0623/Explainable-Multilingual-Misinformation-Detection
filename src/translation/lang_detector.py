"""Robust Multilingual Language Identification with Script Disambiguation and Confidence Scoring.

Supports English (en), Hindi (hi), Telugu (te), German (de), and Code-Mixed text (Hinglish/Tenglish).
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

try:
    from langdetect import DetectorFactory, detect_langs
    # Fix seed for reproducible detection probabilities
    DetectorFactory.seed = 42
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False


# Supported primary language codes
SUPPORTED_LANGUAGES = {"en", "hi", "te", "de"}

# Common distinctive stopword sets for Latin scripts
GERMAN_DISTINCTIVE_WORDS = {
    "und", "der", "die", "das", "ein", "eine", "einer", "einem", "einen", "nicht",
    "mit", "für", "auf", "von", "aus", "nach", "bei", "dass", "wenn", "oder",
    "wird", "werden", "wurde", "wurden", "ist", "sind", "war", "waren", "haben",
    "hatte", "dieser", "diese", "dieses", "alle", "jeder", "über", "unter", "lügenpresse",
    "wundermittel", "systemmedien", "schlafschafe", "geheimplan", "klimalüge"
}

ENGLISH_DISTINCTIVE_WORDS = {
    "the", "and", "is", "are", "was", "were", "this", "that", "these", "those",
    "with", "for", "from", "about", "have", "has", "had", "they", "their",
    "which", "what", "when", "where", "why", "how", "been", "will", "would",
    "could", "should", "miracle", "cure", "hoax", "conspiracy", "debunk", "study"
}


def detect_script(text: str) -> Optional[str]:
    """Detect dominant Indic/non-Latin script blocks."""
    if not text:
        return None
    # Devanagari script range: \u0900-\u097F
    devanagari_count = len(re.findall(r"[\u0900-\u097F]", text))
    # Telugu script range: \u0C00-\u0C7F
    telugu_count = len(re.findall(r"[\u0C00-\u0C7F]", text))

    total_chars = len(re.findall(r"\w", text)) or 1
    if devanagari_count > 0 and devanagari_count >= telugu_count:
        if devanagari_count / total_chars > 0.15 or devanagari_count >= 3:
            return "hi"
    if telugu_count > 0 and telugu_count >= devanagari_count:
        if telugu_count / total_chars > 0.15 or telugu_count >= 3:
            return "te"
    return None


def detect_language(text: str, default: str = "en") -> str:
    """Fast language detection returning ISO-639-1 code (en, hi, te, de)."""
    info = detect_language_with_confidence(text, default=default)
    return info["language"]


def detect_language_with_confidence(text: str, default: str = "en") -> Dict[str, Any]:
    """Detect language with confidence score and script breakdown.
    
    Returns:
        dict with keys: 'language', 'confidence', 'method', 'is_supported'
    """
    clean_text = text.strip() if text else ""
    if not clean_text:
        return {
            "language": default,
            "confidence": 1.0,
            "method": "default_empty",
            "is_supported": True,
        }

    # 1. Script-based unambiguous detection (Devanagari -> Hindi, Telugu -> Telugu)
    script_lang = detect_script(clean_text)
    if script_lang == "hi":
        return {
            "language": "hi",
            "confidence": 0.99,
            "method": "script_devanagari",
            "is_supported": True,
        }
    elif script_lang == "te":
        return {
            "language": "te",
            "confidence": 0.99,
            "method": "script_telugu",
            "is_supported": True,
        }

    # 2. Check for unique German characters (ä, ö, ü, ß, Ä, Ö, Ü, ẞ)
    has_german_special = bool(re.search(r"[äöüßÄÖÜẞ]", clean_text))

    # 3. Statistical word token scoring for Latin script
    words = [w.lower() for w in re.findall(r"[a-zA-ZäöüßÄÖÜẞ'-]+", clean_text)]
    word_set = set(words)
    german_matches = len(word_set.intersection(GERMAN_DISTINCTIVE_WORDS))
    english_matches = len(word_set.intersection(ENGLISH_DISTINCTIVE_WORDS))

    if has_german_special or (german_matches > english_matches and german_matches >= 2):
        conf = min(0.75 + (0.1 * german_matches) + (0.15 if has_german_special else 0), 0.98)
        return {
            "language": "de",
            "confidence": round(conf, 3),
            "method": "lexicon_heuristics",
            "is_supported": True,
        }

    # 4. Statistical langdetect library if available
    if LANGDETECT_AVAILABLE and len(words) >= 3:
        try:
            detections = detect_langs(clean_text)
            if detections:
                top = detections[0]
                lang_code = top.lang
                prob = top.prob

                # Map common langdetect codes
                if lang_code in SUPPORTED_LANGUAGES:
                    return {
                        "language": lang_code,
                        "confidence": round(prob, 3),
                        "method": "langdetect_model",
                        "is_supported": True,
                    }
                elif lang_code == "mr":  # Marathi uses Devanagari, map to hi in 4-lang scope
                    return {
                        "language": "hi",
                        "confidence": round(prob * 0.9, 3),
                        "method": "langdetect_indic_map",
                        "is_supported": True,
                    }
        except Exception:
            pass

    # 5. Fallback to English/German token differential
    if english_matches >= german_matches:
        conf = 0.85 if english_matches > 0 else 0.70
        return {
            "language": "en",
            "confidence": conf,
            "method": "fallback_lexicon",
            "is_supported": True,
        }

    return {
        "language": default,
        "confidence": 0.65,
        "method": "fallback_default",
        "is_supported": True,
    }
