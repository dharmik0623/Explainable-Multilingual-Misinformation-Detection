"""Multilingual and Indic script text normalization utilities."""
from __future__ import annotations

import re
import unicodedata
from typing import List

# Specific Zero-Width Joiner and Non-Joiner characters common in Indic scripts
ZERO_WIDTH_CHARS = re.compile(r"[\u200B-\u200D\uFEFF]")
MULTIPLE_WHITESPACE = re.compile(r"\s+")
EXCESSIVE_PUNCTUATION = re.compile(r"([!?.,])\1{2,}")


def normalize_text(text: str, preserve_case: bool = False) -> str:
    """Normalize multilingual text for English, Hindi, Telugu, and German.

    1. Applies Unicode NFC normalization.
    2. Strips problematic Zero-Width characters from Indic scripts.
    3. Normalizes smart quotes, em-dashes, and typographical oddities.
    4. Replaces excessive repeated punctuation (e.g., '!!!!!!' -> '!!!').
    5. Normalizes whitespace while preserving emotional sentence markers.
    """
    if not isinstance(text, str):
        return ""

    # Unicode NFC normalization
    cleaned = unicodedata.normalize("NFC", text)

    # Remove zero-width characters (ZWJ, ZWNJ, BOM)
    cleaned = ZERO_WIDTH_CHARS.sub("", cleaned)

    # Normalize typographic quotes and dashes
    cleaned = (
        cleaned.replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .replace("–", "-")
        .replace("—", "-")
        .replace("…", "...")
    )

    # Condense excessive repeated punctuation while preserving emphasis
    cleaned = EXCESSIVE_PUNCTUATION.sub(r"\1\1\1", cleaned)

    # Normalize whitespace
    cleaned = MULTIPLE_WHITESPACE.sub(" ", cleaned).strip()

    if not preserve_case:
        # Note: lowercasing only affects Latin scripts (EN, DE), Devanagari and Telugu remain unaffected
        cleaned = cleaned.lower()

    return cleaned


def tokenize_multilingual(text: str) -> List[str]:
    """Tokenize multilingual text including Indic scripts and German compounds."""
    normalized = normalize_text(text, preserve_case=True)
    # Match words in Latin, Devanagari (\u0900-\u097F), Telugu (\u0C00-\u0C7F), and punctuation markers
    tokens = re.findall(r"[\u0900-\u097F]+|[\u0C00-\u0C7F]+|[\w'-]+|[!?.]{1,3}", normalized)
    return [t for t in tokens if t.strip()]
