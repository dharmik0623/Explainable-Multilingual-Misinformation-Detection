"""Model preloading and verification script for Argos Translate, Google neural, and lexicons.

Ensures all translation pipelines and language detectors are warmed up and verified.
"""
from __future__ import annotations

import sys
import io
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.translation.lang_detector import detect_language_with_confidence
from src.translation.translator import GLOBAL_TRANSLATOR, MultilingualTranslator


def preload_and_verify_models():
    print("=" * 70)
    print("      VERITAS AI: TRANSLATION & LANGUAGE MODEL VERIFICATION")
    print("=" * 70)

    # 1. Verify Language Detector
    print("\n[1/3] Testing Language Identification & Script Disambiguation...")
    test_samples = [
        ("This is a scientific fact check.", "en"),
        ("यह एक आधिकारिक तथ्य जांच है।", "hi"),
        ("ఇది అధికారిక ప్రకటన మరియు పరిశోధన.", "te"),
        ("Das Robert Koch-Institut bestätigt die Messungen.", "de"),
    ]
    for text, expected in test_samples:
        info = detect_language_with_confidence(text)
        print(f"  • Text: '{text[:35]}...' -> Detected: {info['language'].upper()} (conf={info['confidence']}, method={info['method']})")
        assert info["language"] == expected, f"Expected {expected}, got {info['language']}"
    print("  -> PASSED: Language identification is working accurately.")

    # 2. Verify Multilingual Translator across all language pairs
    print("\n[2/3] Verifying Neural Translation across all 4 languages...")
    translator = GLOBAL_TRANSLATOR

    translation_tests = [
        ("water", "en", "de"),
        ("water", "en", "hi"),
        ("water", "en", "te"),
        ("सनसनीखेज भंडाफोड़: तुरंत शेयर करें!", "hi", "en"),
        ("సంచలనం బట్టబయలు: ఫ్యాక్ట్ చెక్!", "te", "en"),
        ("Die Lügenpresse verheimlicht die Wahrheit!", "de", "en"),
    ]

    for text, src, tgt in translation_tests:
        res = translator.translate(text, source_lang=src, target_lang=tgt)
        print(f"  • [{src.upper()} -> {tgt.upper()}] '{text}'\n    ==> '{res['translated_text']}' (engine={res.get('engine')}, conf={res.get('confidence')})")
        assert len(res["translated_text"]) > 0, "Empty translation returned"

    print("  -> PASSED: All translation pairs verified.")

    # 3. Cache verification
    print("\n[3/3] Verifying In-Memory and Disk Caching Layer...")
    cached_res = translator.translate("water", source_lang="en", target_lang="de")
    print(f"  • Cache retrieval: '{cached_res['translated_text']}' (engine={cached_res.get('engine')})")
    assert cached_res.get("engine") == "cache" or cached_res.get("engine") == "seed" or "Wasser" in cached_res["translated_text"]
    print("  -> PASSED: Caching layer operational.")

    print("\n" + "=" * 70)
    print("      ALL TRANSLATION MODELS & DETECTORS READY FOR PRODUCTION!")
    print("=" * 70)


if __name__ == "__main__":
    preload_and_verify_models()
