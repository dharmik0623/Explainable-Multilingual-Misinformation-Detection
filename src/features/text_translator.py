"""Multilingual Text Translation Engine across English, Hindi, Telugu, and German."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from src.data.normalizer import normalize_text, tokenize_multilingual
from src.features.slang_lexicons import match_slang_in_text
from src.features.translator import MULTILINGUAL_GLOSSARY, lookup_token_meaning
from src.features.document_translator import GERMAN_ENGLISH_LEXICON, translate_german_sentence_to_english

# Hindi to English phrase & word glossary
HINDI_ENGLISH_LEXICON: Dict[str, str] = {
    "सनसनीखेज भंडाफोड़": "Sensational expose / massive reveal",
    "गर्म पानी में नींबू और हल्दी मिलाकर पीने से": "drinking hot water mixed with lemon and turmeric",
    "कैंसर का चमत्कारी इलाज": "miracle cure for cancer",
    "100% गारंटी के साथ होता है": "is 100% guaranteed",
    "गोदी मीडिया यह सच छुपा रही है": "biased media is concealing this truth",
    "तुरंत शेयर करें": "share immediately",
    "प्रेस सूचना ब्यूरो (पीआईबी) तथ्य जांच के अनुसार": "according to Press Information Bureau (PIB) fact check",
    "हल्दी और नींबू पानी से कैंसर ठीक होने का दावा पूरी तरह फर्जी और भ्रामक है": "the claim of cancer cure from turmeric and lemon water is completely fake and misleading",
    "स्वास्थ्य मंत्रालय ने स्पष्ट किया": "Ministry of Health clarified",
    "देशद्रोहियों की साजिश": "conspiracy of traitors",
    "चुनाव में प्रयोग होने वाली ईवीएम को": "the EVMs used in elections",
    "ब्लूटूथ से हैक करके वोट बदले जा रहे हैं": "are being hacked via Bluetooth to alter votes",
    "सनसनीखेज वीडियो देखें": "watch the sensational video",
    "सबको फॉरवर्ड करें": "forward to everyone",
    "भारत निर्वाचन आयोग ने आधिकारिक बयान में दोहराया": "Election Commission of India reiterated in an official statement",
    "ईवीएम स्टैंडअलोन मशीनें हैं": "EVMs are standalone machines",
    "फ्री रिचार्ज योजना": "free mobile recharge scheme",
    "इस लिंक पर क्लिक करके 3 महीने का 5G फ्री रिचार्ज तुरंत पाएं": "click this link to get 3 months of free 5G recharge immediately",
    "10 दोस्तों को भेजें वरना ऑफर रद्द हो जाएगा": "send to 10 friends otherwise offer will be cancelled",
    "नमस्ते": "Hello / Greetings",
    "धन्यवाद": "Thank you",
    "हाँ": "Yes",
    "नहीं": "No",
    "कृपया": "Please",
    "यह": "This",
    "वह": "That",
    "है": "is",
    "हैं": "are",
    "था": "was",
    "थी": "was",
    "थे": "were",
    "होगा": "will be",
    "का": "of",
    "की": "of",
    "के": "of",
    "में": "in",
    "पर": "on / at",
    "से": "from / with",
    "को": "to",
    "और": "and",
    "या": "or",
    "लेकिन": "but",
    "क्योंकि": "because",
    "अगर": "if",
    "तो": "then",
    "समाचार": "news",
    "सत्य": "truth",
    "झूठ": "falsehood / lie",
    "सरकार": "government",
    "डॉक्टर": "doctor",
    "अस्पताल": "hospital",
    "वैज्ञानिक": "scientist",
    "अध्ययन": "study / research",
    "पुष्टि": "confirmation / verified",
}

# Telugu to English phrase & word glossary
TELUGU_ENGLISH_LEXICON: Dict[str, str] = {
    "సంచలనం బట్టబయలు": "Sensational expose / uncovered truth",
    "వేడి నీళ్లలో నిమ్మరసం, పసుపు కలిపి తాగితే": "drinking hot water mixed with lemon juice and turmeric",
    "క్యాన్సర్ పూర్తిగా నయమవుతుంది": "cancer is completely cured",
    "ప్రభుత్వం దాచిపెట్టిన రహస్యం ఇది": "this is a secret concealed by the government",
    "తక్షణమే అందరికీ పంపండి": "send immediately to everyone",
    "వైద్యుల పరిశోధన మరియు నిపుణుల వెల్లడి ప్రకారం": "according to medical research and expert disclosures",
    "పసుపు నిమ్మరసం క్యాన్సర్‌ను నయం చేయలేవు": "turmeric and lemon juice cannot cure cancer",
    "అధికారిక ప్రకటన ద్వారా ఫ్యాక్ట్ చెక్ ధృవీకరించింది": "fact check verified via official announcement",
    "షాకింగ్ న్యూస్": "shocking news",
    "ఈ రాత్రి 12 గంటలకు ఫోన్లకు తీవ్రమైన కాస్మిక్ కిరణాలు రానున్నాయి": "intense cosmic rays will hit phones tonight at 12 AM",
    "ఫోన్లు స్విచ్ ఆఫ్ చేయండి": "switch off your phones",
    "తీవ్ర హెచ్చరిక అందరికీ షేర్ చేయండి": "severe warning share with everyone",
    "శాస్త్రవేత్తల బృందం మరియు నాసా స్పష్టం చేసిన వివరాల ప్రకారం": "according to clarifications by scientists and NASA",
    "కాస్మిక్ కిరణాల వల్ల ఫోన్లు పేలిపోతాయనే వదంతులు పూర్తిగా అవాస్తవం": "rumors that cosmic rays cause phones to explode are completely false",
    "ఉచిత రీఛార్జ్ మోసం": "free recharge scam",
    "ప్రతి ఒక్కరికీ రూ. 500 ఉచిత రీఛార్జ్ లభిస్తుంది": "everyone receives a free Rs. 500 recharge",
    "వెంటనే ఈ లింక్ ఓపెన్ చేసి పది గ్రూపుల్లో షేర్ చేయండి": "open this link immediately and share in ten groups",
    "నమస్కారం": "Hello / Greetings",
    "ధన్యవాదాలు": "Thank you",
    "అవును": "Yes",
    "కాదు": "No",
    "దయచేసి": "Please",
    "ఇది": "This",
    "అది": "That",
    "ఉంది": "is / exists",
    "ఉన్నారు": "are",
    "మరియు": "and",
    "లేదా": "or",
    "కానీ": "but",
    "వార్తలు": "news",
    "నిజం": "truth",
    "అబద్ధం": "lie / untruth",
    "వైద్యుడు": "doctor",
    "ఆసుపత్రి": "hospital",
    "శాస్త్రవేత్త": "scientist",
}

# Reverse English to Hindi/Telugu/German mappings for reverse translation
ENGLISH_TO_HINDI: Dict[str, str] = {
    "hello": "नमस्ते",
    "thank you": "धन्यवाद",
    "breaking news": "ताज़ा ख़बर",
    "shocking revelation": "चौंकाने वाला खुलासा",
    "miracle cure": "चमत्कारी इलाज",
    "cancer": "कैंसर",
    "lemon": "नींबू",
    "turmeric": "हल्दी",
    "hot water": "गर्म पानी",
    "government": "सरकार",
    "official statement": "आधिकारिक बयान",
    "fact check": "तथ्य जांच",
    "ministry of health": "स्वास्थ्य मंत्रालय",
    "peer-reviewed study": "समीक्षित वैज्ञानिक अध्ययन",
    "confirmed": "पुष्टि की गई",
    "fake news": "फर्जी खबर",
    "rumor": "अफवाह",
    "share immediately": "तुरंत शेयर करें",
    "forward to all": "सबको फॉरवर्ड करें",
}

ENGLISH_TO_TELUGU: Dict[str, str] = {
    "hello": "నమస్కారం",
    "thank you": "ధన్యవాదాలు",
    "breaking news": "తాజా వార్తలు",
    "shocking news": "షాకింగ్ న్యూస్",
    "miracle cure": "అద్భుత ఔషధం",
    "cancer": "క్యాన్సర్",
    "lemon juice": "నిమ్మరసం",
    "turmeric": "పసుపు",
    "government": "ప్రభుత్వం",
    "official announcement": "అధికారిక ప్రకటన",
    "fact check": "ఫ్యాక్ట్ చెక్",
    "medical research": "వైద్యుల పరిశోధన",
    "confirmed": "ధృవీకరించబడింది",
    "fake news": "నకిలీ వార్త",
    "rumors": "వదంతులు",
    "send immediately": "తక్షణమే పంపండి",
}

ENGLISH_TO_GERMAN: Dict[str, str] = {
    "hello": "Hallo",
    "thank you": "Vielen Dank",
    "breaking news": "Eilmeldung",
    "shocking revelation": "Schockierende Enthüllung",
    "miracle cure": "Wundermittel",
    "cancer": "Krebs",
    "lemon juice": "Zitronensaft",
    "baking soda": "Backpulver",
    "government": "Regierung",
    "official statement": "Offizielle Stellungnahme",
    "fact check": "Faktencheck",
    "scientific study": "Wissenschaftliche Studie",
    "confirmed": "Bestätigt",
    "fake news": "Falschmeldung / Desinformation",
    "conspiracy": "Verschwörung",
    "share immediately": "Sofort teilen",
}


def detect_language(text: str) -> str:
    """Detect source language from character distributions and script blocks."""
    if not text or not text.strip():
        return "en"

    has_devanagari = bool(re.search(r"[\u0900-\u097F]", text))
    has_telugu = bool(re.search(r"[\u0C00-\u0C7F]", text))
    has_german_markers = bool(re.search(r"[äöüßÄÖÜẞ]", text)) or any(
        w in text.lower() for w in ["der", "die", "das", "und", "ist", "wundermittel", "lügenpresse", "nicht"]
    )

    if has_devanagari:
        return "hi"
    elif has_telugu:
        return "te"
    elif has_german_markers:
        return "de"
    return "en"


def translate_text(text: str, source_lang: Optional[str] = None, target_lang: str = "en") -> Dict[str, Any]:
    """Translate text between Hindi, Telugu, German, and English with linguistic analysis."""
    clean_text = normalize_text(text, preserve_case=True)
    if not clean_text:
        return {
            "original_text": text,
            "translated_text": "",
            "source_lang": source_lang or "auto",
            "target_lang": target_lang,
            "detected_slang": [],
        }

    detected_src = source_lang if source_lang and source_lang != "auto" else detect_language(clean_text)

    # 1. German to English
    if detected_src == "de" and target_lang == "en":
        translated = translate_german_sentence_to_english(clean_text)

    # 2. Hindi to English
    elif detected_src == "hi" and target_lang == "en":
        translated = clean_text
        # Multi-word matches
        sorted_phrases = sorted(HINDI_ENGLISH_LEXICON.keys(), key=len, reverse=True)
        for phrase in sorted_phrases:
            pattern = re.compile(re.escape(phrase), re.IGNORECASE)
            translated = pattern.sub(HINDI_ENGLISH_LEXICON[phrase], translated)

        # Word-by-word replacement for remaining words
        tokens = tokenize_multilingual(translated)
        out_tokens = []
        for t in tokens:
            t_clean = t.strip()
            if t_clean in HINDI_ENGLISH_LEXICON:
                out_tokens.append(HINDI_ENGLISH_LEXICON[t_clean])
            elif t_clean in MULTILINGUAL_GLOSSARY:
                out_tokens.append(MULTILINGUAL_GLOSSARY[t_clean]["translation"])
            else:
                out_tokens.append(t)
        translated = " ".join(out_tokens)
        translated = re.sub(r"\s+([.,!?;:])", r"\1", translated)

    # 3. Telugu to English
    elif detected_src == "te" and target_lang == "en":
        translated = clean_text
        sorted_phrases = sorted(TELUGU_ENGLISH_LEXICON.keys(), key=len, reverse=True)
        for phrase in sorted_phrases:
            pattern = re.compile(re.escape(phrase), re.IGNORECASE)
            translated = pattern.sub(TELUGU_ENGLISH_LEXICON[phrase], translated)

        tokens = tokenize_multilingual(translated)
        out_tokens = []
        for t in tokens:
            t_clean = t.strip()
            if t_clean in TELUGU_ENGLISH_LEXICON:
                out_tokens.append(TELUGU_ENGLISH_LEXICON[t_clean])
            elif t_clean in MULTILINGUAL_GLOSSARY:
                out_tokens.append(MULTILINGUAL_GLOSSARY[t_clean]["translation"])
            else:
                out_tokens.append(t)
        translated = " ".join(out_tokens)
        translated = re.sub(r"\s+([.,!?;:])", r"\1", translated)

    # 4. English to Hindi
    elif detected_src == "en" and target_lang == "hi":
        translated = clean_text
        for k, v in ENGLISH_TO_HINDI.items():
            pattern = re.compile(re.escape(k), re.IGNORECASE)
            translated = pattern.sub(v, translated)

    # 5. English to Telugu
    elif detected_src == "en" and target_lang == "te":
        translated = clean_text
        for k, v in ENGLISH_TO_TELUGU.items():
            pattern = re.compile(re.escape(k), re.IGNORECASE)
            translated = pattern.sub(v, translated)

    # 6. English to German
    elif detected_src == "en" and target_lang == "de":
        translated = clean_text
        for k, v in ENGLISH_TO_GERMAN.items():
            pattern = re.compile(re.escape(k), re.IGNORECASE)
            translated = pattern.sub(v, translated)

    else:
        translated = clean_text

    # Check for slang / misinformation markers in the text
    slang_matches = match_slang_in_text(clean_text, language=detected_src)

    return {
        "original_text": clean_text,
        "translated_text": translated.strip(),
        "source_lang": detected_src,
        "target_lang": target_lang,
        "detected_slang": slang_matches,
    }
