"""Feature extraction and linguistic lexicon modules for multilingual misinformation detection."""
from src.features.slang_lexicons import SLANG_LEXICONS, get_all_slang_words, match_slang_in_text

__all__ = ["SLANG_LEXICONS", "get_all_slang_words", "match_slang_in_text"]
