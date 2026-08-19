"""End-to-End Test Run Demonstration for Multilingual Misinformation Detection.

Tests live inference and explainability across English, Hindi, Telugu, and German claims.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import joblib

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.explainability.explainer import MultilingualMisinformationExplainer

TEST_CASES = [
    {
        "lang": "hi",
        "lang_name": "Hindi (हिन्दी)",
        "type": "Viral Misinformation (Sensational Expose + Miracle Hoax)",
        "text": "सनसनीखेज भंडाफोड़: गर्म पानी में नींबू और हल्दी मिलाकर पीने से कैंसर का चमत्कारी इलाज 100% गारंटी के साथ होता है। गोदी मीडिया यह सच छुपा रही है, तुरंत शेयर करें!",
    },
    {
        "lang": "hi",
        "lang_name": "Hindi (हिन्दी)",
        "type": "Official Factual Debunk (PIB Verified)",
        "text": "प्रेस सूचना ब्यूरो (पीआईबी) तथ्य जांच के अनुसार, हल्दी और नींबू पानी से कैंसर ठीक होने का दावा पूरी तरह फर्जी और भ्रामक है। स्वास्थ्य मंत्रालय ने स्पष्ट किया।",
    },
    {
        "lang": "te",
        "lang_name": "Telugu (తెలుగు)",
        "type": "Viral Misinformation (WhatsApp Rumor + Miracle Drug)",
        "text": "సంచలనం బట్టబయలు: వేడి నీళ్లలో నిమ్మరసం, పసుపు కలిపి తాగితే క్యాన్సర్ పూర్తిగా నయమవుతుంది. ప్రభుత్వం దాచిపెట్టిన రహస్యం ఇది, తక్షణమే అందరికీ పంపండి!",
    },
    {
        "lang": "te",
        "lang_name": "Telugu (తెలుగు)",
        "type": "Official Factual Clarification (Medical Research)",
        "text": "వైద్యుల పరిశోధన మరియు నిపుణుల వెల్లడి ప్రకారం పసుపు నిమ్మరసం క్యాన్సర్‌ను నయం చేయలేవు. అధికారిక ప్రకటన ద్వారా ఫ్యాక్ట్ చెక్ ధృవీకరించింది.",
    },
    {
        "lang": "de",
        "lang_name": "German (Deutsch)",
        "type": "Telegram Misinformation (Querdenker Slang)",
        "text": "AUFGEDECKT: Die Lügenpresse und Systemmedien verheimlichen, dass Zitronensaft mit Backpulver ein 100% Wundermittel gegen Krebs ist. Sofort teilen bevor es gelöscht wird!",
    },
    {
        "lang": "de",
        "lang_name": "German (Deutsch)",
        "type": "Official Factual Report (RKI & Science)",
        "text": "Laut Robert Koch-Institut (RKI) und Onkologen gibt es keinen wissenschaftlichen Nachweis für eine Heilwirkung von Backpulver bei Krebs. Faktencheck widerlegt den Mythos.",
    },
    {
        "lang": "en",
        "lang_name": "English",
        "type": "Clickbait Misinformation (Conspiracy + Miracle Cure)",
        "text": "SHOCKING REVELATION: Drinking boiled ginger water is a 100% natural miracle cure for cancer that big pharma doesn't want you to know. Forward to everyone before deleted!",
    },
    {
        "lang": "en",
        "lang_name": "English",
        "type": "Peer-Reviewed Scientific Evidence (The Lancet)",
        "text": "According to a peer-reviewed study published in The Lancet, there is no clinical evidence that ginger water cures cancer, as confirmed by medical oncologists.",
    },
]


def run_test():
    print("=" * 80)
    print("      MULTILINGUAL MISINFORMATION DETECTION: LIVE TEST RUN")
    print("=" * 80)

    model_path = Path("models/hybrid_slang_logistic_regression.joblib")
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}. Please train models first.")
        return

    print(f"Loading trained hybrid model from: {model_path}")
    model = joblib.load(model_path)
    explainer = MultilingualMisinformationExplainer(model)
    print("Model & Explainer initialized successfully.\n")

    for idx, case in enumerate(TEST_CASES, 1):
        print("-" * 80)
        print(f"[{idx}/{len(TEST_CASES)}] LANGUAGE: {case['lang_name']} | TYPE: {case['type']}")
        print(f"TEXT: \"{case['text']}\"")
        print("-" * 80)

        exp = explainer.explain(case["text"], language=case["lang"])

        # Verdict
        label = exp["label"].upper()
        conf = exp["confidence"] * 100
        risk = exp["misinformation_risk_score"] * 100

        print(f"  -> PREDICTION          : {label} ({conf:.1f}% Confidence | {risk:.1f}% Misinfo Risk)")
        print(f"  -> SUMMARY RATIONALE   : {exp['summary']}")

        # Native slang detected
        slang = exp["slang_matches"]
        print(f"  -> SLANG / CUES ({len(slang)})    : ", end="")
        if slang:
            slang_strs = [f"'{m['term']}' [{m['category'].replace('_', ' ')}: {m['gloss']}]" for m in slang]
            print("\n       * " + "\n       * ".join(slang_strs))
        else:
            print("None explicitly matched (relied on subword N-grams)")

        # Top salient tokens
        top_tokens = sorted(exp["token_attributions"], key=lambda x: abs(x["attribution"]), reverse=True)[:4]
        token_strs = [f"{t['token']} ({t['score']:+.3f})" for t in top_tokens]
        print(f"  -> TOP SALIENT TOKENS  : {', '.join(token_strs)}")

        # Faithfulness Deletion Drop
        f = exp["faithfulness"]
        print(f"  -> FAITHFULNESS (DROP) : Top-1 Drop: {f.get('deletion_drop_top_1', 0.0):+.3f} | Top-3 Drop: {f.get('deletion_drop_top_3', 0.0):+.3f}")
        print()

    print("=" * 80)
    print("  ALL 8 TEST RUNS COMPLETED SUCCESSFULLY WITH EXPLANATIONS & METRICS!")
    print("=" * 80)


if __name__ == "__main__":
    run_test()
