# VERITAS AI: Multilingual Misinformation & Translation Intelligence API Documentation

## Overview
VERITAS AI provides a unified REST API for explainable multilingual misinformation detection, native slang explainability, bilingual token attributions, and neural translation across **English (en), Hindi (hi), Telugu (te), and German (de)**.

Base URL: `http://127.0.0.1:8000` (or `http://127.0.0.1:8080`)

---

## Endpoints

### 1. `POST /api/translate` & `POST /api/translate-text`
Translate text between any supported languages with automatic neural engine failover, language identification, and slang detection.

#### Request Body
```json
{
  "text": "सनसनीखेज भंडाफोड़: तुरंत शेयर करें!",
  "source_lang": "auto",
  "target_lang": "en"
}
```

#### Response (200 OK)
```json
{
  "original_text": "सनसनीखेज भंडाफोड़: तुरंत शेयर करें!",
  "translated_text": "Sensational expose: Share immediately!",
  "source_lang": "hi",
  "target_lang": "en",
  "confidence": 0.96,
  "engine": "google_neural",
  "detected_slang": [
    {
      "term": "सनसनीखेज",
      "category": "sensationalism_slang",
      "gloss": "Sensational / Shocking",
      "polarity": "misinformation"
    },
    {
      "term": "भंडाफोड़",
      "category": "misinformation_triggers",
      "gloss": "Expose / Bust / Unmasking",
      "polarity": "misinformation"
    }
  ]
}
```

---

### 2. `POST /api/predict`
Predict whether a social media claim is `misinformation` or `reliable` with confidence and risk scores.

#### Request Body
```json
{
  "text": "AUFGEDECKT: Die Lügenpresse verheimlicht das Wundermittel!",
  "language": "de",
  "translate_to_english": true
}
```

#### Response (200 OK)
```json
{
  "text": "AUFGEDECKT: Die Lügenpresse verheimlicht das Wundermittel!",
  "translated_text": "REVEALED: The lying press is concealing the miracle cure!",
  "label": "misinformation",
  "confidence": 0.985,
  "misinformation_risk_score": 0.985,
  "slang_count": 3,
  "summary": "Flagged as MISINFORMATION (98% confidence). Detected 3 viral/sensational markers ('Lügenpresse', 'Wundermittel')."
}
```

---

### 3. `POST /api/explain`
Generate rich explainability artifacts: bilingual token attribution heatmaps, slang analysis, and faithfulness metrics.

#### Request Body
```json
{
  "text": "సంచలనం బట్టబయలు: వేడి నీళ్లలో నిమ్మరసం తాగితే క్యాన్సర్ నయమవుతుంది.",
  "language": "te",
  "translate_to_english": true
}
```

#### Response (200 OK)
```json
{
  "label": "misinformation",
  "confidence": 0.972,
  "misinformation_risk_score": 0.972,
  "original_text": "సంచలనం బట్టబయలు: వేడి నీళ్లలో నిమ్మరసం తాగితే క్యాన్సర్ నయమవుతుంది.",
  "translated_text": "Sensation Revealed: Drinking lemon juice in hot water cures cancer.",
  "is_translated": true,
  "token_attributions": [ ... ],
  "translated_attributions": [ ... ],
  "slang_matches": [ ... ],
  "faithfulness": {
    "deletion_drop_top_1": 0.42,
    "deletion_drop_top_3": 0.68,
    "deletion_drop_top_5": 0.81,
    "translated_sufficiency_top_3": 0.91
  },
  "summary": "Flagged as MISINFORMATION (97% confidence)."
}
```

---

### 4. `GET /api/languages`
Get supported languages, metadata, and translation pairs.

#### Response (200 OK)
```json
{
  "en": "English",
  "hi": "Hindi (हिन्दी / Hinglish)",
  "te": "Telugu (తెలుగు / Tenglish)",
  "de": "German (Deutsch)"
}
```

---

### 5. `GET /api/examples`
Returns preloaded real-world verified examples for all supported languages with both misinformation claims and official fact-checks.
