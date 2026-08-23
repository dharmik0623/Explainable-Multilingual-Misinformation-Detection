"""Production Multilingual Translation Engine with Multi-Engine Neural & Offline Dual-Layers.

Supports bidirectional translation between English (en), Hindi (hi), Telugu (te), and German (de).
Integrates deep-translator, Argos Translate, MyMemory, and a high-coverage offline rule lexicon.
"""
from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from src.translation.cache import GLOBAL_TRANSLATION_CACHE, TranslationCache
from src.translation.lang_detector import detect_language, detect_language_with_confidence

logger = logging.getLogger(__name__)

# Try importing deep_translator engines
try:
    from deep_translator import GoogleTranslator, MyMemoryTranslator
    DEEP_TRANSLATOR_AVAILABLE = True
except ImportError:
    DEEP_TRANSLATOR_AVAILABLE = False

# Try importing argostranslate
try:
    import argostranslate.package
    import argostranslate.translate
    ARGOS_AVAILABLE = True
except ImportError:
    ARGOS_AVAILABLE = False


# Comprehensive bidirectional offline lexicon for zero-connectivity environments
OFFLINE_LEXICON: Dict[str, Dict[str, str]] = {
    # Nouns
    "water": {"de": "Wasser", "hi": "पानी", "te": "నీరు"},
    "milk": {"de": "Milch", "hi": "दूध", "te": "పాలు"},
    "tea": {"de": "Tee", "hi": "चाय", "te": "టీ"},
    "coffee": {"de": "Kaffee", "hi": "कॉफ़ी", "te": "కాఫీ"},
    "food": {"de": "Essen", "hi": "खाना", "te": "ఆహారం"},
    "bread": {"de": "Brot", "hi": "रोटी", "te": "రొట్టె"},
    "apple": {"de": "Apfel", "hi": "सेब", "te": "ఆపిల్"},
    "lemon": {"de": "Zitrone", "hi": "नींबू", "te": "నిమ్మకాయ"},
    "lemon juice": {"de": "Zitronensaft", "hi": "नींबू का रस", "te": "నిమ్మరసం"},
    "turmeric": {"de": "Kurkuma", "hi": "हल्दी", "te": "పసుపు"},
    "baking soda": {"de": "Backpulver", "hi": "बेकिंग सोडा", "te": "వంట సోడా"},
    "medicine": {"de": "Medizin", "hi": "दवा", "te": "మందు"},
    "cure": {"de": "Heilung", "hi": "इलाज", "te": "చికిత్స"},
    "miracle cure": {"de": "Wundermittel", "hi": "चमत्कारी इलाज", "te": "అద్భుత ఔషధం"},
    "doctor": {"de": "Arzt", "hi": "डॉक्टर", "te": "వైద్యుడు"},
    "hospital": {"de": "Krankenhaus", "hi": "अस्पताल", "te": "ఆసుపత్రి"},
    "health": {"de": "Gesundheit", "hi": "स्वास्थ्य", "te": "ఆరోగ్యం"},
    "illness": {"de": "Krankheit", "hi": "बीमारी", "te": "వ్యాధి"},
    "cancer": {"de": "Krebs", "hi": "कैंसर", "te": "క్యాన్సర్"},
    "virus": {"de": "Virus", "hi": "वायरस", "te": "వైరస్"},
    "vaccine": {"de": "Impfstoff", "hi": "टीका", "te": "టీకా"},
    "government": {"de": "Regierung", "hi": "सरकार", "te": "ప్రభుత్వం"},
    "police": {"de": "Polizei", "hi": "पुलिस", "te": "పోలీసులు"},
    "news": {"de": "Nachrichten", "hi": "समाचार", "te": "వార్తలు"},
    "fake news": {"de": "Falschmeldung", "hi": "फर्जी खबर", "te": "నకిలీ వార్త"},
    "rumor": {"de": "Gerücht", "hi": "अफवाह", "te": "వదంతులు"},
    "truth": {"de": "Wahrheit", "hi": "सच", "te": "నిజం"},
    "lie": {"de": "Lüge", "hi": "झूठ", "te": "అబద్ధం"},
    "science": {"de": "Wissenschaft", "hi": "विज्ञान", "te": "సైన్స్"},
    "study": {"de": "Studie", "hi": "अध्ययन", "te": "పరిశోధన"},
    "research": {"de": "Forschung", "hi": "अनुसंधान", "te": "పరిశోధన"},
    "report": {"de": "Bericht", "hi": "रिपोर्ट", "te": "నివేదిక"},
    "people": {"de": "Menschen", "hi": "लोग", "te": "ప్రజలు"},
    "world": {"de": "Welt", "hi": "दुनिया", "te": "ప్రపంచం"},
    "money": {"de": "Geld", "hi": "पैसा", "te": "డబ్బు"},
    "phone": {"de": "Telefon", "hi": "फ़ोन", "te": "ఫోన్"},
    "internet": {"de": "Internet", "hi": "इंटरनेट", "te": "ఇంటర్నెట్"},
    # Verbs
    "drink": {"de": "trinken", "hi": "पीना", "te": "తాగడం"},
    "eat": {"de": "essen", "hi": "खाना", "te": "తినడం"},
    "help": {"de": "helfen", "hi": "मदद करना", "te": "సహాయం చేయడం"},
    "share": {"de": "teilen", "hi": "शेयर करना", "te": "షేర్ చేయడం"},
    "forward": {"de": "weiterleiten", "hi": "फॉरवर्ड करना", "te": "ఫార్వార్డ్ చేయడం"},
    "know": {"de": "wissen", "hi": "जानना", "te": "తెలుసుకోవడం"},
    "see": {"de": "sehen", "hi": "देखना", "te": "చూడటం"},
    "hide": {"de": "verstecken", "hi": "छुपाना", "te": "దాచడం"},
    "confirm": {"de": "bestätigen", "hi": "पुष्टि करना", "te": "ధృవీకరించడం"},
    # Adjectives
    "good": {"de": "gut", "hi": "अच्छा", "te": "మంచి"},
    "bad": {"de": "schlecht", "hi": "बुरा", "te": "చెడు"},
    "hot": {"de": "heiß", "hi": "गर्म", "te": "వేడి"},
    "cold": {"de": "kalt", "hi": "ठंडा", "te": "చల్లని"},
    "true": {"de": "wahr", "hi": "सत्य", "te": "నిజమైన"},
    "false": {"de": "falsch", "hi": "झूठा", "te": "తప్పుడు"},
    "urgent": {"de": "dringend", "hi": "तुरंत", "te": "అత్యవసరం"},
    "secret": {"de": "geheim", "hi": "गुप्त", "te": "రహస్యం"},
    "dangerous": {"de": "gefährlich", "hi": "खतरनाक", "te": "ప్రమాదకరం"},
}


class MultilingualTranslator:
    """Enterprise-grade multilingual translation manager with multi-engine failover and caching."""

    def __init__(self, cache: Optional[TranslationCache] = None) -> None:
        self.cache = cache or GLOBAL_TRANSLATION_CACHE
        self._argos_installed_languages = None

    def _query_google_neural(self, text: str, src: str, tgt: str) -> Optional[str]:
        """Query Google Neural Machine Translation via deep-translator or direct endpoint."""
        if DEEP_TRANSLATOR_AVAILABLE:
            try:
                s = "auto" if src == "auto" else src
                gt = GoogleTranslator(source=s, target=tgt)
                res = gt.translate(text)
                if res and res.strip():
                    return res.strip()
            except Exception as e:
                logger.debug("deep_translator GoogleTranslator failed: %s", e)

        # Resilient direct Google Translate API endpoint fallback
        try:
            sl_param = "auto" if src == "auto" else src
            url = "https://translate.googleapis.com/translate_a/single?" + urllib.parse.urlencode({
                "client": "gtx",
                "sl": sl_param,
                "tl": tgt,
                "dt": "t",
                "q": text,
            })
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            )
            with urllib.request.urlopen(req, timeout=4.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data and data[0]:
                    translated = "".join([part[0] for part in data[0] if part and part[0]])
                    if translated and translated.strip():
                        return translated.strip()
        except Exception as e:
            logger.debug("Direct Google Translate fallback failed: %s", e)

        return None

    def _query_mymemory_neural(self, text: str, src: str, tgt: str) -> Optional[str]:
        """Query MyMemory Neural API with response sanitization."""
        s = "en" if src == "auto" else src
        if DEEP_TRANSLATOR_AVAILABLE:
            try:
                mm = MyMemoryTranslator(source=s, target=tgt)
                res = mm.translate(text)
                if res and not res.startswith("MYMEMORY WARNING"):
                    return res.strip()
            except Exception:
                pass

        try:
            url = "https://api.mymemory.translated.net/get?" + urllib.parse.urlencode({
                "q": text,
                "langpair": f"{s}|{tgt}",
            })
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("responseStatus") == 200 and data.get("responseData"):
                    trans = data["responseData"].get("translatedText")
                    if trans and not trans.startswith("MYMEMORY WARNING"):
                        return trans.strip()
        except Exception:
            pass
        return None

    def _query_argos_neural(self, text: str, src: str, tgt: str) -> Optional[str]:
        """Query local Argos Translate engine if language packages are installed."""
        if not ARGOS_AVAILABLE:
            return None
        try:
            s = "en" if src == "auto" else src
            installed = argostranslate.translate.get_installed_languages()
            from_lang = next((l for l in installed if l.code == s), None)
            to_lang = next((l for l in installed if l.code == tgt), None)
            if from_lang and to_lang:
                translation = from_lang.get_translation(to_lang)
                if translation:
                    return translation.translate(text)
        except Exception as e:
            logger.debug("Argos translation failed: %s", e)
        return None

    def _offline_rule_translate(self, text: str, src: str, tgt: str) -> str:
        """Bidirectional offline fallback dictionary translating single words and phrases."""
        clean = text.strip()
        if not clean:
            return ""

        clean_lower = clean.lower()

        # 1. Exact phrase / word match
        if src == "en" and clean_lower in OFFLINE_LEXICON and tgt in OFFLINE_LEXICON[clean_lower]:
            rep = OFFLINE_LEXICON[clean_lower][tgt]
            return rep.capitalize() if clean[0].isupper() else rep

        # Reverse match (e.g. "Wasser" DE -> "water" EN, "पानी" HI -> "water" EN)
        if tgt == "en":
            for en_word, translations in OFFLINE_LEXICON.items():
                for l_code, l_word in translations.items():
                    if (src in ("auto", l_code)) and clean_lower == l_word.lower():
                        return en_word.capitalize() if clean[0].isupper() else en_word

        # Cross-language match (e.g. DE -> HI via EN)
        for en_word, translations in OFFLINE_LEXICON.items():
            for l_code, l_word in translations.items():
                if (src in ("auto", l_code)) and clean_lower == l_word.lower():
                    if tgt in translations:
                        return translations[tgt]

        # 2. Token-by-token replacement
        tokens = re.findall(r"[\w'-]+|[^\w\s]", clean)
        translated_tokens = []
        for tok in tokens:
            tok_lower = tok.lower()
            translated = False

            if src == "en" and tok_lower in OFFLINE_LEXICON and tgt in OFFLINE_LEXICON[tok_lower]:
                rep = OFFLINE_LEXICON[tok_lower][tgt]
                translated_tokens.append(rep.capitalize() if tok[0].isupper() else rep)
                translated = True
            elif tgt == "en":
                for en_w, trans_dict in OFFLINE_LEXICON.items():
                    for l_code, l_w in trans_dict.items():
                        if (src in ("auto", l_code)) and tok_lower == l_w.lower():
                            translated_tokens.append(en_w.capitalize() if tok[0].isupper() else en_w)
                            translated = True
                            break
                    if translated:
                        break

            if not translated:
                translated_tokens.append(tok)

        result = " ".join(translated_tokens)
        result = re.sub(r"\s+([.,!?;:])", r"\1", result)
        result = re.sub(r"([(\[{])\s+", r"\1", result)
        result = re.sub(r"\s+([)\]}])", r"\1", result)
        return result

    def translate(
        self,
        text: str,
        source_lang: Optional[str] = "auto",
        target_lang: str = "en",
    ) -> Dict[str, Any]:
        """Translate text with multi-tier neural failover, auto-detection, and caching."""
        if not text or not text.strip():
            return {
                "original_text": text,
                "translated_text": "",
                "source_lang": source_lang or "en",
                "target_lang": target_lang,
                "confidence": 1.0,
                "engine": "none",
            }

        clean_text = text.strip()
        src_lang = source_lang if source_lang and source_lang != "auto" else detect_language(clean_text)

        # Same language optimization
        if src_lang == target_lang:
            return {
                "original_text": clean_text,
                "translated_text": clean_text,
                "source_lang": src_lang,
                "target_lang": target_lang,
                "confidence": 1.0,
                "engine": "identity",
            }

        # Check Cache
        cached = self.cache.get(clean_text, src_lang, target_lang)
        if cached:
            return {
                "original_text": clean_text,
                "translated_text": cached,
                "source_lang": src_lang,
                "target_lang": target_lang,
                "confidence": 0.98,
                "engine": "cache",
            }

        # Handle long texts by sentence chunking
        if len(clean_text) > 1200:
            sentences = re.split(r"(?<=[.!?।\n])\s+", clean_text)
            translated_chunks = []
            for s in sentences:
                if s.strip():
                    chunk_res = self.translate(s, source_lang=src_lang, target_lang=target_lang)
                    translated_chunks.append(chunk_res["translated_text"])
            full_trans = " ".join(translated_chunks)
            self.cache.set(clean_text, src_lang, target_lang, full_trans, engine="chunked_neural")
            return {
                "original_text": clean_text,
                "translated_text": full_trans,
                "source_lang": src_lang,
                "target_lang": target_lang,
                "confidence": 0.95,
                "engine": "chunked_neural",
            }

        # 1. Tier 1: Google Neural Machine Translation
        neural_out = self._query_google_neural(clean_text, src_lang, target_lang)
        if neural_out:
            self.cache.set(clean_text, src_lang, target_lang, neural_out, engine="google_neural")
            return {
                "original_text": clean_text,
                "translated_text": neural_out,
                "source_lang": src_lang,
                "target_lang": target_lang,
                "confidence": 0.96,
                "engine": "google_neural",
            }

        # 2. Tier 2: Argos Translate (Local Neural)
        argos_out = self._query_argos_neural(clean_text, src_lang, target_lang)
        if argos_out:
            self.cache.set(clean_text, src_lang, target_lang, argos_out, engine="argos_neural")
            return {
                "original_text": clean_text,
                "translated_text": argos_out,
                "source_lang": src_lang,
                "target_lang": target_lang,
                "confidence": 0.92,
                "engine": "argos_neural",
            }

        # 3. Tier 3: MyMemory Neural API
        mymemory_out = self._query_mymemory_neural(clean_text, src_lang, target_lang)
        if mymemory_out:
            self.cache.set(clean_text, src_lang, target_lang, mymemory_out, engine="mymemory_neural")
            return {
                "original_text": clean_text,
                "translated_text": mymemory_out,
                "source_lang": src_lang,
                "target_lang": target_lang,
                "confidence": 0.88,
                "engine": "mymemory_neural",
            }

        # 4. Tier 4: Offline Rule Lexicon Fallback
        offline_out = self._offline_rule_translate(clean_text, src_lang, target_lang)
        self.cache.set(clean_text, src_lang, target_lang, offline_out, engine="offline_lexicon")
        return {
            "original_text": clean_text,
            "translated_text": offline_out,
            "source_lang": src_lang,
            "target_lang": target_lang,
            "confidence": 0.70,
            "engine": "offline_lexicon",
        }

    def translate_batch(
        self,
        texts: List[str],
        source_lang: Optional[str] = "auto",
        target_lang: str = "en",
    ) -> List[Dict[str, Any]]:
        """Translate a batch of texts sequentially with caching and progress."""
        return [self.translate(t, source_lang=source_lang, target_lang=target_lang) for t in texts]


# Global singleton instance
GLOBAL_TRANSLATOR = MultilingualTranslator()


def get_translator() -> MultilingualTranslator:
    """Get global MultilingualTranslator instance."""
    return GLOBAL_TRANSLATOR
