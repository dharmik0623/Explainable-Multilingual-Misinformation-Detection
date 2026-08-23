"""Feature extractors combining subword TF-IDF and native slang linguistic cues.

Supports monolingual and bilingual (original + English translated) feature representations as outlined in the research roadmap.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import hstack, issparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from src.data.normalizer import normalize_text, tokenize_multilingual
from src.features.slang_lexicons import SLANG_LEXICONS, match_slang_in_text
from src.translation.translator import GLOBAL_TRANSLATOR

# Explicit debunking and negation keywords across languages
DEBUNK_NEGATION_KEYWORDS = {
    "en": ["debunk", "debunked", "debunks", "false", "fake", "hoax", "untrue", "refuted", "myth", "no evidence", "clarified", "denied", "advisory", "warns against"],
    "de": ["widerlegt", "falsch", "falschmeldung", "mythos", "kein nachweis", "unwahr", "widerlegen", "entkräftet", "dementiert", "gutachten", "stellungnahme"],
    "hi": ["फर्जी", "भ्रामक", "गलत", "तथ्यहीन", "तथ्य जांच", "खंडन", "स्पष्ट किया", "दावा गलत", "अफवाह है"],
    "te": ["అవాస్తవం", "నకిలీ", "తప్పు", "ఖండించింది", "ఫ్యాక్ట్ చెక్", "ధృవీకరించింది", "వదంతులు"],
}


class SlangLinguisticFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract dense linguistic, slang, debunking, and rhetorical feature vectors from text.
    
    Supports optional translation-to-English pipeline for bilingual feature extraction.
    """

    def __init__(
        self,
        languages: Sequence[str] | None = None,
        translate_to_english: bool = False,
    ) -> None:
        self.languages = list(languages) if languages else ["en", "hi", "te", "de"]
        self.translate_to_english = translate_to_english

    def fit(self, X: Sequence[str], y: Any = None) -> "SlangLinguisticFeatureExtractor":
        return self

    def _extract_single_vector(self, text: str) -> List[float]:
        """Extract a 19-dimensional dense linguistic feature vector from a single text."""
        norm_text = normalize_text(str(text), preserve_case=True)
        text_lower = norm_text.lower()
        tokens = tokenize_multilingual(norm_text)
        token_count = max(len(tokens), 1)
        char_count = max(len(norm_text), 1)

        # Match native slang & rhetorical markers across languages
        matches = match_slang_in_text(norm_text)

        cat_counts: Dict[str, int] = {
            "misinformation_triggers": 0,
            "sensationalism_slang": 0,
            "urgency_forwarding_cues": 0,
            "miracle_pseudoscience": 0,
            "reliable_verification_markers": 0,
        }

        for m in matches:
            cat = m["category"]
            if cat in cat_counts:
                cat_counts[cat] += 1

        total_misinfo_cues = (
            cat_counts["misinformation_triggers"]
            + cat_counts["sensationalism_slang"]
            + cat_counts["urgency_forwarding_cues"]
            + cat_counts["miracle_pseudoscience"]
        )
        total_reliable_cues = cat_counts["reliable_verification_markers"]

        # Count explicit debunking and negation terms
        debunk_count = 0
        for lang, kws in DEBUNK_NEGATION_KEYWORDS.items():
            for kw in kws:
                if kw in text_lower:
                    debunk_count += 1

        # When explicit debunk markers appear with authority cues, invert polarity strongly
        debunk_authority_interaction = float(debunk_count * (total_reliable_cues + 1.0))
        net_slang_polarity = float(total_misinfo_cues - (total_reliable_cues * 2.0 + debunk_count * 2.5))

        # Punctuation and emotional intensity cues
        excl_count = len(re.findall(r"!", norm_text))
        qmark_count = len(re.findall(r"\?", norm_text))
        quotes_count = len(re.findall(r'["\']', norm_text))
        upper_chars = sum(1 for c in norm_text if c.isupper())
        upper_ratio = upper_chars / char_count

        # Density metrics
        slang_density = len(matches) / token_count
        misinfo_density = total_misinfo_cues / token_count
        reliable_density = (total_reliable_cues + debunk_count) / token_count

        return [
            float(cat_counts["misinformation_triggers"]),
            float(cat_counts["sensationalism_slang"]),
            float(cat_counts["urgency_forwarding_cues"]),
            float(cat_counts["miracle_pseudoscience"]),
            float(cat_counts["reliable_verification_markers"]),
            float(total_misinfo_cues),
            float(total_reliable_cues),
            float(debunk_count),
            debunk_authority_interaction,
            net_slang_polarity,
            slang_density,
            misinfo_density,
            reliable_density,
            float(excl_count),
            float(qmark_count),
            float(quotes_count),
            upper_ratio,
            float(token_count),
            float(char_count),
        ]

    def transform(self, X: Sequence[str]) -> np.ndarray:
        features_list: List[List[float]] = []
        translate_en = getattr(self, "translate_to_english", False)
        for raw_text in X:
            orig_vec = self._extract_single_vector(raw_text)

            if translate_en:
                # Bilingual feature extraction (original + translated)
                trans_res = GLOBAL_TRANSLATOR.translate(str(raw_text), source_lang="auto", target_lang="en")
                trans_text = trans_res.get("translated_text", "")
                trans_vec = self._extract_single_vector(trans_text)
                combined = orig_vec + trans_vec
                features_list.append(combined)
            else:
                features_list.append(orig_vec)

        return np.array(features_list, dtype=np.float32)



def create_hybrid_feature_union(
    word_max_features: int = 15000,
    char_max_features: int = 25000,
    word_ngram_range: tuple[int, int] = (1, 3),
    char_ngram_range: tuple[int, int] = (3, 5),
    languages: Sequence[str] | None = None,
    translate_to_english: bool = False,
) -> FeatureUnion:
    """Create a hybrid FeatureUnion combining word-level TF-IDF, subword char-level TF-IDF, and slang metrics."""
    word_tfidf = TfidfVectorizer(
        ngram_range=word_ngram_range,
        max_features=word_max_features,
        sublinear_tf=True,
        min_df=1,
        tokenizer=tokenize_multilingual,
        token_pattern=None,
    )

    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=char_ngram_range,
        max_features=char_max_features,
        sublinear_tf=True,
        min_df=1,
    )

    slang_extractor = SlangLinguisticFeatureExtractor(
        languages=languages,
        translate_to_english=translate_to_english,
    )

    return FeatureUnion([
        ("word_tfidf", word_tfidf),
        ("char_tfidf", char_tfidf),
        ("slang_features", slang_extractor),
    ])
