"""Translation module for multilingual misinformation detection with Argos, Google, and offline fallback."""
from src.translation.cache import GLOBAL_TRANSLATION_CACHE, TranslationCache
from src.translation.lang_detector import detect_language, detect_language_with_confidence
from src.translation.translator import GLOBAL_TRANSLATOR, MultilingualTranslator, get_translator

__all__ = [
    "MultilingualTranslator",
    "get_translator",
    "GLOBAL_TRANSLATOR",
    "detect_language",
    "detect_language_with_confidence",
    "TranslationCache",
    "GLOBAL_TRANSLATION_CACHE",
]
