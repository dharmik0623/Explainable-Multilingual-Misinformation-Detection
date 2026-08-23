"""Unit tests for the MultilingualTranslator, language detector, and caching layers."""
from __future__ import annotations

import unittest

from src.translation.cache import TranslationCache
from src.translation.lang_detector import detect_language, detect_language_with_confidence
from src.translation.translator import MultilingualTranslator, get_translator


class TestLanguageDetector(unittest.TestCase):
    def test_hindi_script_detection(self):
        text = "सनसनीखेज भंडाफोड़: तुरंत शेयर करें!"
        info = detect_language_with_confidence(text)
        self.assertEqual(info["language"], "hi")
        self.assertGreaterEqual(info["confidence"], 0.9)

    def test_telugu_script_detection(self):
        text = "సంచలనం బట్టబయలు: వేడి నీళ్లలో నిమ్మరసం తాగండి."
        info = detect_language_with_confidence(text)
        self.assertEqual(info["language"], "te")
        self.assertGreaterEqual(info["confidence"], 0.9)

    def test_german_detection(self):
        text = "Die Lügenpresse und Systemmedien verheimlichen das Wundermittel gegen Krebs."
        info = detect_language_with_confidence(text)
        self.assertEqual(info["language"], "de")
        self.assertGreaterEqual(info["confidence"], 0.75)

    def test_english_detection_no_false_german_positives(self):
        # English sentences containing words like "die" or "is" should still detect as English
        text = "Many people die from cancer if they do not receive proper medicine."
        info = detect_language_with_confidence(text)
        self.assertEqual(info["language"], "en")


class TestMultilingualTranslator(unittest.TestCase):
    def setUp(self):
        self.translator = get_translator()

    def test_english_to_german_translation(self):
        res = self.translator.translate("water", source_lang="en", target_lang="de")
        self.assertIn("translated_text", res)
        self.assertIn("wasser", res["translated_text"].lower())

    def test_english_to_hindi_translation(self):
        res = self.translator.translate("water", source_lang="en", target_lang="hi")
        self.assertIn("translated_text", res)
        self.assertIn("पानी", res["translated_text"])

    def test_english_to_telugu_translation(self):
        res = self.translator.translate("water", source_lang="en", target_lang="te")
        self.assertIn("translated_text", res)
        self.assertIn("నీరు", res["translated_text"])

    def test_hindi_to_english_translation(self):
        res = self.translator.translate("सनसनीखेज भंडाफोड़: तुरंत शेयर करें!", source_lang="hi", target_lang="en")
        self.assertIn("translated_text", res)
        self.assertGreater(len(res["translated_text"]), 5)
        # Should not return untranslated Devanagari
        self.assertFalse(bool(res["translated_text"].startswith("सनसनीखेज")))

    def test_telugu_to_english_translation(self):
        res = self.translator.translate("సంచలనం బట్టబయలు: ఫ్యాక్ట్ చెక్!", source_lang="te", target_lang="en")
        self.assertIn("translated_text", res)
        self.assertGreater(len(res["translated_text"]), 5)

    def test_german_to_english_sentence_translation(self):
        text = "AUFGEDECKT: Die Lügenpresse verheimlicht das Wundermittel gegen Krebs."
        res = self.translator.translate(text, source_lang="de", target_lang="en")
        self.assertIn("translated_text", res)
        trans_lower = res["translated_text"].lower()
        self.assertTrue("revealed" in trans_lower or "exposed" in trans_lower or "uncovered" in trans_lower)
        self.assertTrue("cancer" in trans_lower or "krebs" in trans_lower)

    def test_caching_layer(self):
        cache = TranslationCache()
        cache.set("hello world", "en", "de", "Hallo Welt", engine="test")
        hit = cache.get("hello world", "en", "de")
        self.assertEqual(hit, "Hallo Welt")


if __name__ == "__main__":
    unittest.main()
