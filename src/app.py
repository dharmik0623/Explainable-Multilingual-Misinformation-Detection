"""Interactive Web Application and REST API for Explainable Multilingual Misinformation Detection & Translation.

Features:
- Research-grade Bilingual Explainability & Cross-Lingual Attribution Pipeline (Argos/Google Neural)
- Dual-Heatmap Visualization (Original Language + Cross-Lingual English Attribution)
- Dedicated Live Multilingual Text Translator with Instant Neural & Offline Failover
- Multilingual Speech AI (Voice Input & Audio Playback for EN, HI, TE, DE)
- File Upload & Sentence-by-Sentence Document Translation & Audit
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.explainability.bilingual_explainer import BilingualExplainer
from src.explainability.explainer import MultilingualMisinformationExplainer
from src.features.document_translator import (
    analyze_and_translate_document,
    parse_uploaded_file,
    translate_german_sentence_to_english,
)
from src.features.slang_lexicons import SLANG_LEXICONS
from src.features.text_translator import translate_text
from src.features.translator import lookup_token_meaning
from src.translation.lang_detector import detect_language, detect_language_with_confidence
from src.translation.translator import GLOBAL_TRANSLATOR, MultilingualTranslator, get_translator

app = FastAPI(
    title="VERITAS AI — Explainable Multilingual Misinformation & Translation Intelligence",
    description="Multilingual detection system with native slang explainability, bilingual token attributions, file & text translator, and Speech AI.",
    version="2.5.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load preferred production model
MODEL_PATH = Path("models/hybrid_slang_logistic_regression.joblib")
if not MODEL_PATH.exists():
    MODEL_PATH = Path("models/standard_tfidf_logistic_regression.joblib")

explainer: Optional[MultilingualMisinformationExplainer] = None
bilingual_explainer: Optional[BilingualExplainer] = None

if MODEL_PATH.exists():
    try:
        model = joblib.load(MODEL_PATH)
        explainer = MultilingualMisinformationExplainer(model)
        bilingual_explainer = BilingualExplainer(explainer)
        print(f"Loaded explainer and bilingual explainer with model: {MODEL_PATH}")
    except Exception as e:
        print(f"Warning: Could not load model from {MODEL_PATH}: {e}")


class ClaimRequest(BaseModel):
    text: str
    language: Optional[str] = None
    translate_to_english: Optional[bool] = True


class WordLookupRequest(BaseModel):
    word: str
    language: Optional[str] = None


class TranslateTextRequest(BaseModel):
    text: str
    source_lang: Optional[str] = "auto"
    target_lang: Optional[str] = "en"


SAMPLE_CLAIMS = [
    # ===== HINDI CLAIMS =====
    {
        "language": "hi",
        "category": "Health & Miracle Hoax",
        "title": "Hindi Viral Forward (Slang: भंडाफोड़, गोदी मीडिया)",
        "text": "सनसनीखेज भंडाफोड़: गर्म पानी में नींबू और हल्दी मिलाकर पीने से कैंसर का चमत्कारी इलाज 100% गारंटी के साथ होता है। गोदी मीडिया यह सच छुपा रही है, तुरंत शेयर करें!",
    },
    {
        "language": "hi",
        "category": "Official Debunk",
        "title": "Hindi Official Debunk (PIB Fact Check)",
        "text": "प्रेस सूचना ब्यूरो (पीआईबी) तथ्य जांच के अनुसार, हल्दी और नींबू पानी से कैंसर ठीक होने का दावा पूरी तरह फर्जी और भ्रामक है। स्वास्थ्य मंत्रालय ने स्पष्ट किया।",
    },
    {
        "language": "hi",
        "category": "Elections & Politics",
        "title": "Hindi EVM Hacking Rumor (Slang: साजिश, सनसनीखेज)",
        "text": "देशद्रोहियों की साजिश: चुनाव में प्रयोग होने वाली ईवीएम को ब्लूटूथ से हैक करके वोट बदले जा रहे हैं। सनसनीखेज वीडियो देखें और सबको फॉरवर्ड करें!",
    },
    {
        "language": "hi",
        "category": "Official Governance",
        "title": "Hindi Election Commission Official Statement",
        "text": "भारत निर्वाचन आयोग ने आधिकारिक बयान में दोहराया कि ईवीएम स्टैंडअलोन मशीनें हैं जिनमें ब्लूटूथ, वाईफाई या इंटरनेट की कोई कनेक्टिविटी नहीं होती।",
    },
    {
        "language": "hi",
        "category": "Financial / Scam",
        "title": "Hindi Free 5G Recharge Phishing Scam",
        "text": "फ्री रिचार्ज योजना: इस लिंक पर क्लिक करके 3 महीने का 5G फ्री रिचार्ज तुरंत पाएं। 10 दोस्तों को भेजें वरना ऑफर रद्द हो जाएगा।",
    },

    # ===== TELUGU CLAIMS =====
    {
        "language": "te",
        "category": "Health & Miracle Hoax",
        "title": "Telugu WhatsApp Forward (Slang: సంచలనం, బట్టబయలు)",
        "text": "సంచలనం బట్టబయలు: వేడి నీళ్లలో నిమ్మరసం, పసుపు కలిపి తాగితే క్యాన్సర్ పూర్తిగా నయమవుతుంది. ప్రభుత్వం దాచిపెట్టిన రహస్యం ఇది, తక్షణమే అందరికీ పంపండి!",
    },
    {
        "language": "te",
        "category": "Official Debunk",
        "title": "Telugu Fact Check (Medical Research)",
        "text": "వైద్యుల పరిశోధన మరియు నిపుణుల వెల్లడి ప్రకారం పసుపు నిమ్మరసం క్యాన్సర్‌ను నయం చేయలేవు. అధికారిక ప్రకటన ద్వారా ఫ్యాక్ట్ చెక్ ధృవీకరించింది.",
    },
    {
        "language": "te",
        "category": "Social & Fear-Mongering",
        "title": "Telugu Cosmic Radiation Phone Hoax (Slang: తీవ్ర హెచ్చరిక)",
        "text": "షాకింగ్ న్యూస్: ఈ రాత్రి 12 గంటలకు ఫోన్లకు తీవ్రమైన కాస్మిక్ కిరణాలు రానున్నాయి, ఫోన్లు స్విచ్ ఆఫ్ చేయండి. తీవ్ర హెచ్చరిక అందరికీ షేర్ చేయండి!",
    },
    {
        "language": "te",
        "category": "Scientific Clarification",
        "title": "Telugu NASA & Science Clarification",
        "text": "శాస్త్రవేత్తల బృందం మరియు నాసా స్పష్టం చేసిన వివరాల ప్రకారం కాస్మిక్ కిరణాల వల్ల ఫోన్లు పేలిపోతాయనే వదంతులు పూర్తిగా అవాస్తవం.",
    },
    {
        "language": "te",
        "category": "Financial / Scam",
        "title": "Telugu Free Recharge Phishing Link (Slang: మోసం, ఉచిత రీఛార్జ్)",
        "text": "ఉచిత రీఛార్జ్ మోసం: ప్రతి ఒక్కరికీ రూ. 500 ఉచిత రీఛార్జ్ లభిస్తుంది, వెంటనే ఈ లింక్ ఓపెన్ చేసి పది గ్రూపుల్లో షేర్ చేయండి!",
    },

    # ===== GERMAN CLAIMS =====
    {
        "language": "de",
        "category": "Querdenker / Health",
        "title": "German Telegram Forward (Slang: Lügenpresse, Wundermittel)",
        "text": "AUFGEDECKT: Die Lügenpresse und Systemmedien verheimlichen, dass Zitronensaft mit Backpulver ein 100% Wundermittel gegen Krebs ist. Sofort teilen bevor es gelöscht wird!",
    },
    {
        "language": "de",
        "category": "Official Debunk",
        "title": "German RKI Fact Check & Science Report",
        "text": "Laut Robert Koch-Institut (RKI) und Onkologen gibt es keinen wissenschaftlichen Nachweis für eine Heilwirkung von Backpulver bei Krebs. Faktencheck widerlegt den Mythos.",
    },
    {
        "language": "de",
        "category": "Conspiracy / Climate",
        "title": "German Chemtrails & Climate Conspiracy (Slang: Klimalüge, Schlafschafe)",
        "text": "Geheimplan der Eliten: Mit Chemtrails wird die Bevölkerung vergiftet und die Klimalüge aufrechterhalten. Schlafschafe wacht endlich auf!",
    },
    {
        "language": "de",
        "category": "Scientific Research",
        "title": "German DWD & Environmental Agency Report",
        "text": "Der Deutsche Wetterdienst und das Umweltbundesamt bestätigen anhand von Messungen, dass Kondensstreifen aus harmlosem Eiskristallen bestehen.",
    },

    # ===== ENGLISH CLAIMS =====
    {
        "language": "en",
        "category": "Health & Clickbait",
        "title": "English Clickbait Hoax (Slang: SHOCKING REVELATION, Miracle Cure)",
        "text": "SHOCKING REVELATION: Drinking boiled ginger water is a 100% natural miracle cure for cancer that big pharma doesn't want you to know. Forward to everyone before deleted!",
    },
    {
        "language": "en",
        "category": "Peer-Reviewed Study",
        "title": "English Lancet Peer-Reviewed Study",
        "text": "According to a peer-reviewed study published in The Lancet, there is no clinical evidence that ginger water cures cancer, as confirmed by medical oncologists.",
    },
    {
        "language": "en",
        "category": "Technology & Health",
        "title": "English 5G Flu Conspiracy (Slang: Deep State, Sheeple)",
        "text": "Urgent warning: The government is deploying 5G radiation towers secretly to induce flu symptoms. Wake up sheeple and share before deleted!",
    },
    {
        "language": "en",
        "category": "World Health Organization",
        "title": "English WHO Clinical Trials Confirmation",
        "text": "World Health Organization (WHO) confirmed after comprehensive controlled clinical trials that 5G radio frequency emissions meet safety standards and do not cause illness.",
    },
]


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {"status": "ok", "model_loaded": explainer is not None, "model_path": str(MODEL_PATH)}


@app.get("/api/examples")
def get_examples() -> List[Dict[str, Any]]:
    return SAMPLE_CLAIMS


@app.get("/api/examples/{language}")
def get_examples_by_language(language: str) -> List[Dict[str, Any]]:
    if language == "all":
        return SAMPLE_CLAIMS
    return [e for e in SAMPLE_CLAIMS if e.get("language") == language]


@app.get("/api/sample-files")
def get_sample_files() -> List[Dict[str, Any]]:
    files = []
    dir_path = Path("data/sample_german_files")
    if dir_path.exists():
        for p in dir_path.glob("*.txt"):
            files.append({
                "filename": p.name,
                "title": p.stem.replace("_", " ").title(),
                "content": p.read_text(encoding="utf-8"),
            })
    return files


@app.get("/api/languages")
def get_languages() -> Dict[str, Any]:
    return {
        "en": "English",
        "hi": "Hindi (हिन्दी / Hinglish)",
        "te": "Telugu (తెలుగు / Tenglish)",
        "de": "German (Deutsch)",
    }


@app.get("/api/lexicons")
def get_lexicons() -> Dict[str, Any]:
    return SLANG_LEXICONS


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    metrics_path = Path("results/tables/baseline_test_metrics.csv")
    if not metrics_path.exists():
        return {"error": "Metrics table not found."}
    import pandas as pd
    df = pd.read_csv(metrics_path)
    return {"metrics": df.to_dict(orient="records")}


@app.post("/api/lookup-word")
def lookup_word(req: WordLookupRequest) -> Dict[str, Any]:
    return lookup_token_meaning(req.word, language=req.language)


@app.post("/api/translate")
@app.post("/api/translate-text")
def handle_translate_text(req: TranslateTextRequest) -> Dict[str, Any]:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text provided.")
    return translate_text(req.text, source_lang=req.source_lang, target_lang=req.target_lang or "en")


@app.post("/api/predict")
def predict_claim(req: ClaimRequest) -> Dict[str, Any]:
    if not explainer:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text provided.")

    if bilingual_explainer and req.translate_to_english:
        bilingual_res = bilingual_explainer.explain_bilingual(req.text, source_lang=req.language, translate_to_english=True)
        return {
            "text": req.text,
            "translated_text": bilingual_res["translated_text"],
            "label": bilingual_res["label"],
            "confidence": bilingual_res["confidence"],
            "misinformation_risk_score": bilingual_res["misinformation_risk_score"],
            "slang_count": len(bilingual_res["slang_matches"]),
            "summary": bilingual_res["summary"],
            "is_translated": bilingual_res["is_translated"],
        }
    else:
        exp = explainer.explain(req.text, language=req.language)
        return {
            "text": exp["text"],
            "label": exp["label"],
            "confidence": exp["confidence"],
            "misinformation_risk_score": exp["misinformation_risk_score"],
            "slang_count": len(exp["slang_matches"]),
            "summary": exp["summary"],
            "is_translated": False,
        }


@app.post("/api/explain")
def explain_claim(req: ClaimRequest) -> Dict[str, Any]:
    if not explainer:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text provided.")

    if bilingual_explainer and req.translate_to_english:
        bilingual_res = bilingual_explainer.explain_bilingual(
            req.text,
            source_lang=req.language,
            translate_to_english=True,
        )
        html_repr = explainer.render_html(bilingual_res["original_explanation"])
        bilingual_res["html"] = html_repr
        bilingual_res["text"] = bilingual_res["original_text"]
        bilingual_res["token_attributions"] = bilingual_res["original_explanation"]["token_attributions"]
        bilingual_res["translated_attributions"] = bilingual_res["translated_explanation"]["token_attributions"]
        return bilingual_res
    else:
        exp = explainer.explain(req.text, language=req.language)
        html_repr = explainer.render_html(exp)
        exp["html"] = html_repr
        exp["is_translated"] = False
        exp["translated_text"] = exp["text"]
        exp["translated_attributions"] = []
        return exp


@app.post("/api/upload-file")
async def upload_file(
    file: Optional[UploadFile] = File(None),
    raw_text: Optional[str] = Form(None),
    filename: Optional[str] = Form(None),
) -> Dict[str, Any]:
    if not explainer:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    content = ""
    actual_filename = filename or "document.txt"

    if file:
        file_bytes = await file.read()
        actual_filename = file.filename or actual_filename
        content = parse_uploaded_file(file_bytes, actual_filename)
    elif raw_text:
        content = raw_text.strip()
    else:
        raise HTTPException(status_code=400, detail="No file or text content provided.")

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file contained no extractable text.")

    analysis = analyze_and_translate_document(content, explainer, filename=actual_filename)
    return analysis


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>VERITAS AI — Explainable Multilingual Misinformation & Translation Intelligence</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-canvas: #050811;
            --bg-surface: #0a0f1d;
            --bg-card: rgba(14, 22, 41, 0.78);
            --border-subtle: rgba(99, 102, 241, 0.18);
            --border-glow: rgba(56, 189, 248, 0.4);
            
            --brand-cyan: #06b6d4;
            --brand-blue: #3b82f6;
            --brand-indigo: #6366f1;
            --brand-violet: #8b5cf6;
            
            --status-danger: #f43f5e;
            --status-success: #10b981;
            --status-warn: #f59e0b;
            
            --text-title: #ffffff;
            --text-body: #cbd5e1;
            --text-muted: #94a3b8;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }

        body {
            font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
            background-color: var(--bg-canvas);
            color: var(--text-body);
            min-height: 100vh;
            background-image: 
                radial-gradient(circle at 15% 10%, rgba(56, 189, 248, 0.12) 0%, transparent 40%),
                radial-gradient(circle at 85% 20%, rgba(139, 92, 246, 0.15) 0%, transparent 45%),
                radial-gradient(circle at 50% 90%, rgba(6, 182, 212, 0.08) 0%, transparent 50%),
                linear-gradient(180deg, #050811 0%, #080d1e 100%);
            background-attachment: fixed;
            line-height: 1.6;
            overflow-x: hidden;
        }

        .ambient-glow {
            position: fixed; width: 600px; height: 600px;
            border-radius: 50%; filter: blur(120px); pointer-events: none; z-index: 0;
            opacity: 0.4;
        }
        .glow-1 { top: -100px; left: -100px; background: rgba(59, 130, 246, 0.3); }
        .glow-2 { top: 200px; right: -150px; background: rgba(168, 85, 247, 0.25); }

        .container {
            max-width: 1380px; margin: 0 auto; padding: 24px 24px 60px;
            position: relative; z-index: 1;
        }

        header { text-align: center; margin-bottom: 28px; }

        .top-status-bar {
            display: inline-flex; align-items: center; gap: 10px;
            background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(56, 189, 248, 0.25);
            padding: 6px 18px; border-radius: 9999px; font-size: 12px; font-weight: 700;
            color: #38bdf8; margin-bottom: 16px; backdrop-filter: blur(12px);
            box-shadow: 0 4px 20px rgba(6, 182, 212, 0.15);
        }

        .live-dot {
            width: 8px; height: 8px; border-radius: 50%;
            background: #10b981; box-shadow: 0 0 10px #10b981;
            animation: pulseDot 2s infinite ease-in-out;
        }

        @keyframes pulseDot {
            0% { transform: scale(0.9); opacity: 0.8; }
            50% { transform: scale(1.3); opacity: 1; }
            100% { transform: scale(0.9); opacity: 0.8; }
        }

        h1 {
            font-family: 'Outfit', sans-serif;
            font-size: 40px; font-weight: 900; letter-spacing: -1.2px;
            background: linear-gradient(135deg, #ffffff 20%, #93c5fd 55%, #c084fc 85%, #38bdf8 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }

        .subtitle {
            color: var(--text-muted); font-size: 15px; max-width: 860px;
            margin: 0 auto; font-weight: 400;
        }

        /* 3-Mode Navigation Switcher */
        .mode-nav {
            display: flex; justify-content: center; gap: 12px;
            margin: 22px 0 28px; flex-wrap: wrap;
        }

        .mode-btn {
            background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(255, 255, 255, 0.08);
            color: #94a3b8; padding: 12px 22px; border-radius: 14px;
            font-family: 'Outfit', sans-serif; font-size: 14px; font-weight: 700;
            cursor: pointer; transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
            display: flex; align-items: center; gap: 8px; backdrop-filter: blur(10px);
        }

        .mode-btn:hover {
            color: #ffffff; border-color: rgba(99, 102, 241, 0.4);
            transform: translateY(-2px);
        }

        .mode-btn.active {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.4) 0%, rgba(124, 58, 237, 0.4) 100%);
            border-color: #38bdf8; color: #ffffff;
            box-shadow: 0 6px 24px rgba(56, 189, 248, 0.25), inset 0 1px 0 rgba(255,255,255,0.2);
        }

        .main-grid {
            display: grid; grid-template-columns: 1fr 1.25fr; gap: 24px;
        }

        @media (max-width: 1060px) { .main-grid { grid-template-columns: 1fr; } }

        .glass-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 20px; padding: 24px;
            backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
            box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.05);
            transition: border-color 0.25s;
        }

        .glass-card:hover { border-color: rgba(99, 102, 241, 0.3); }

        .card-header {
            display: flex; align-items: center; justify-content: space-between;
            margin-bottom: 18px; padding-bottom: 12px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        }

        .card-title {
            font-family: 'Outfit', sans-serif; font-size: 18px; font-weight: 700;
            color: #ffffff; display: flex; align-items: center; gap: 10px;
        }

        .lang-tabs { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }

        .lang-btn {
            background: rgba(255, 255, 255, 0.04); border: 1px solid rgba(255, 255, 255, 0.08);
            color: #94a3b8; padding: 7px 14px; border-radius: 10px;
            font-size: 13px; font-weight: 600; cursor: pointer; transition: all 0.2s ease;
        }

        .lang-btn:hover { background: rgba(56, 189, 248, 0.15); color: #ffffff; }

        .lang-btn.active {
            background: linear-gradient(135deg, rgba(6, 182, 212, 0.25) 0%, rgba(59, 130, 246, 0.25) 100%);
            border-color: #38bdf8; color: #ffffff;
            box-shadow: 0 0 14px rgba(56, 189, 248, 0.3);
        }

        .presets-label {
            font-size: 12px; font-weight: 700; text-transform: uppercase;
            color: #64748b; letter-spacing: 0.6px; margin-bottom: 8px;
            display: flex; justify-content: space-between;
        }

        .examples-scroll {
            display: flex; flex-direction: column; gap: 8px;
            max-height: 220px; overflow-y: auto; margin-bottom: 18px; padding-right: 4px;
        }

        .example-chip {
            background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(255, 255, 255, 0.05);
            padding: 10px 14px; border-radius: 12px; font-size: 13px;
            color: #cbd5e1; cursor: pointer; text-align: left; transition: all 0.2s ease;
        }

        .example-chip:hover {
            background: rgba(30, 41, 59, 0.9); border-color: rgba(56, 189, 248, 0.4);
            transform: translateY(-1px); box-shadow: 0 4px 16px rgba(0, 0, 0, 0.4);
        }

        .chip-meta { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }
        .chip-title { font-size: 11px; color: #38bdf8; text-transform: uppercase; font-weight: 800; }
        .chip-category { font-size: 10px; background: rgba(255, 255, 255, 0.06); padding: 2px 7px; border-radius: 4px; color: #94a3b8; }

        /* Speech Bar */
        .speech-bar {
            display: flex; align-items: center; justify-content: space-between;
            margin-bottom: 8px;
        }

        .btn-mic {
            background: rgba(244, 63, 94, 0.12); border: 1px solid rgba(244, 63, 94, 0.4);
            color: #fda4af; font-size: 12px; font-weight: 700;
            padding: 6px 14px; border-radius: 9999px; cursor: pointer;
            display: inline-flex; align-items: center; gap: 6px;
            transition: all 0.2s ease;
        }

        .btn-mic:hover {
            background: rgba(244, 63, 94, 0.25); color: #ffffff; border-color: #f43f5e;
            box-shadow: 0 0 14px rgba(244, 63, 94, 0.4);
        }

        .btn-mic.recording {
            background: #f43f5e; color: #ffffff; border-color: #f43f5e;
            animation: pulseRecord 1.2s infinite ease-in-out;
            box-shadow: 0 0 20px rgba(244, 63, 94, 0.8);
        }

        @keyframes pulseRecord {
            0% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.04); opacity: 0.85; }
            100% { transform: scale(1); opacity: 1; }
        }

        .btn-speak {
            background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.3);
            color: #7dd3fc; font-size: 12px; font-weight: 700;
            padding: 6px 12px; border-radius: 9999px; cursor: pointer;
            display: inline-flex; align-items: center; gap: 6px;
            transition: all 0.2s ease;
        }

        .btn-speak:hover {
            background: rgba(56, 189, 248, 0.25); color: #ffffff; border-color: #38bdf8;
        }

        .translation-toggle-bar {
            display: flex; align-items: center; gap: 10px; margin-bottom: 12px;
            background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(56, 189, 248, 0.2);
            padding: 8px 14px; border-radius: 12px; font-size: 13px; font-weight: 600;
        }

        .translation-toggle-bar input[type="checkbox"] {
            accent-color: #38bdf8; width: 16px; height: 16px; cursor: pointer;
        }

        textarea {
            width: 100%; height: 130px; background: rgba(5, 8, 17, 0.6);
            border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 14px;
            padding: 14px; color: #ffffff; font-family: inherit; font-size: 15px;
            resize: vertical; outline: none; transition: border-color 0.2s, box-shadow 0.2s; margin-bottom: 14px;
        }

        textarea:focus {
            border-color: #38bdf8; box-shadow: 0 0 16px rgba(56, 189, 248, 0.25);
        }

        .btn-analyze {
            width: 100%;
            background: linear-gradient(135deg, #0284c7 0%, #4f46e5 50%, #7c3aed 100%);
            border: none; color: #ffffff; font-family: 'Outfit', sans-serif;
            font-size: 15px; font-weight: 800; padding: 14px; border-radius: 14px;
            cursor: pointer; transition: all 0.25s ease;
            display: flex; align-items: center; justify-content: center; gap: 10px;
            box-shadow: 0 6px 20px rgba(2, 132, 199, 0.35), inset 0 1px 0 rgba(255,255,255,0.25);
        }

        .btn-analyze:hover {
            transform: translateY(-2px); box-shadow: 0 8px 28px rgba(79, 70, 229, 0.45);
        }

        /* Dedicated Text Translator Styles */
        .translator-container {
            display: grid; grid-template-columns: 1fr auto 1fr; gap: 16px; align-items: start;
            margin-bottom: 20px;
        }

        @media (max-width: 900px) {
            .translator-container { grid-template-columns: 1fr; }
        }

        .trans-box {
            background: rgba(15, 23, 42, 0.65); border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px; padding: 18px;
        }

        .trans-bar-top {
            display: flex; justify-content: space-between; align-items: center;
            margin-bottom: 12px;
        }

        .select-lang {
            background: rgba(5, 8, 17, 0.8); border: 1px solid rgba(56, 189, 248, 0.3);
            color: #ffffff; padding: 8px 14px; border-radius: 10px;
            font-family: 'Outfit', sans-serif; font-size: 13px; font-weight: 700; outline: none;
            cursor: pointer;
        }

        .btn-swap {
            background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.3);
            color: #38bdf8; width: 44px; height: 44px; border-radius: 50%;
            display: flex; align-items: center; justify-content: center; font-size: 18px;
            cursor: pointer; transition: all 0.2s ease; margin-top: 50px;
        }

        .btn-swap:hover {
            background: rgba(56, 189, 248, 0.3); color: #ffffff;
            transform: rotate(180deg) scale(1.1);
        }

        .trans-output-box {
            min-height: 140px; background: rgba(5, 8, 17, 0.6); border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px; padding: 14px; font-size: 15px; color: #38bdf8; line-height: 1.7;
            white-space: pre-wrap;
        }

        /* Dropzone for Files */
        .dropzone {
            border: 2px dashed rgba(56, 189, 248, 0.35); border-radius: 16px;
            padding: 32px 20px; text-align: center; background: rgba(6, 182, 212, 0.03);
            cursor: pointer; transition: all 0.25s ease; margin-bottom: 16px;
        }

        .dropzone:hover, .dropzone.dragover {
            background: rgba(6, 182, 212, 0.08); border-color: #38bdf8;
            transform: scale(1.008); box-shadow: 0 8px 24px rgba(6, 182, 212, 0.15);
        }

        .dropzone-icon { font-size: 40px; margin-bottom: 8px; }
        .dropzone-text { font-family: 'Outfit', sans-serif; font-size: 16px; font-weight: 700; color: #ffffff; }
        .dropzone-sub { font-size: 12px; color: var(--text-muted); margin-top: 4px; }

        .file-status-badge {
            background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.4);
            color: #6ee7b7; padding: 6px 12px; border-radius: 8px; font-size: 12px;
            font-weight: 600; display: inline-flex; align-items: center; gap: 6px; margin-bottom: 14px;
        }

        /* Dual Pane */
        .dual-pane {
            display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px;
        }

        @media (max-width: 860px) { .dual-pane { grid-template-columns: 1fr; } }

        .pane-box {
            background: rgba(5, 8, 17, 0.6); border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px; padding: 18px; max-height: 380px; overflow-y: auto;
        }

        .pane-title {
            font-family: 'Outfit', sans-serif; font-size: 13px; font-weight: 800;
            text-transform: uppercase; letter-spacing: 0.6px; color: #38bdf8;
            margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center;
        }

        .pane-content {
            font-size: 14px; line-height: 1.8; white-space: pre-wrap; color: #e2e8f0;
        }

        .sentence-row {
            background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 12px; padding: 14px; margin-bottom: 10px;
        }

        .sentence-header {
            display: flex; justify-content: space-between; font-size: 11px;
            color: var(--text-muted); margin-bottom: 6px; align-items: center;
        }

        .sentence-german { font-size: 13px; color: #94a3b8; margin-bottom: 6px; font-style: italic; }
        .sentence-english { font-size: 14px; color: #ffffff; font-weight: 600; }

        /* Verdict Banners */
        .result-empty { text-align: center; padding: 80px 20px; color: var(--text-muted); }

        .verdict-banner {
            border-radius: 16px; padding: 18px 22px; margin-bottom: 20px;
            display: flex; align-items: center; justify-content: space-between;
        }

        .verdict-banner.misinformation {
            background: linear-gradient(135deg, rgba(244, 63, 94, 0.18) 0%, rgba(136, 19, 55, 0.25) 100%);
            border: 1px solid rgba(244, 63, 94, 0.5); color: #fda4af;
            box-shadow: 0 8px 30px rgba(244, 63, 94, 0.2);
        }

        .verdict-banner.reliable {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.18) 0%, rgba(6, 78, 59, 0.25) 100%);
            border: 1px solid rgba(16, 185, 129, 0.5); color: #6ee7b7;
            box-shadow: 0 8px 30px rgba(16, 185, 129, 0.2);
        }

        .verdict-title { font-family: 'Outfit', sans-serif; font-size: 22px; font-weight: 900; text-transform: uppercase; letter-spacing: 0.5px; }

        .risk-gauge-container { margin-bottom: 22px; }

        .risk-labels {
            display: flex; justify-content: space-between; font-size: 13px;
            font-weight: 700; margin-bottom: 6px;
        }

        .progress-track {
            height: 12px; background: rgba(255, 255, 255, 0.08); border-radius: 9999px;
            overflow: hidden; position: relative;
        }

        .progress-fill {
            height: 100%; border-radius: 9999px; transition: width 0.7s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .translated-claim-card {
            background: rgba(6, 182, 212, 0.07); border: 1px solid rgba(56, 189, 248, 0.3);
            border-radius: 14px; padding: 14px 18px; margin-bottom: 18px;
        }

        .translated-claim-header {
            display: flex; justify-content: space-between; align-items: center;
            font-size: 11px; font-weight: 800; text-transform: uppercase; color: #38bdf8;
            margin-bottom: 6px;
        }

        .heatmap-box {
            background: rgba(5, 8, 17, 0.65); border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px; padding: 18px; margin-bottom: 20px;
        }

        .section-tag {
            font-size: 12px; font-weight: 800; text-transform: uppercase;
            letter-spacing: 0.6px; color: #94a3b8; margin-bottom: 10px;
            display: flex; justify-content: space-between; align-items: center;
        }

        .interactive-hint {
            font-size: 11px; color: #38bdf8; font-weight: 700;
            text-transform: none; display: inline-flex; align-items: center; gap: 4px;
        }

        .heatmap-content { font-size: 16px; line-height: 2.4; }

        .token-tag {
            display: inline-block; padding: 3px 9px; margin: 3px 2px;
            border-radius: 8px; font-weight: 600; transition: all 0.18s ease;
            cursor: pointer; position: relative;
        }

        .token-tag:hover {
            transform: translateY(-2px) scale(1.08); box-shadow: 0 4px 16px rgba(0,0,0,0.6);
            outline: 2px solid #38bdf8;
        }

        .token-tag.selected-token {
            outline: 2px solid #ffffff !important; box-shadow: 0 0 18px rgba(56, 189, 248, 0.9);
            transform: scale(1.1);
        }

        /* Word Inspector Card */
        .inspector-panel {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(10, 15, 30, 0.98) 100%);
            border: 1px solid rgba(56, 189, 248, 0.45); border-radius: 14px;
            padding: 18px; margin-bottom: 20px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.6);
            animation: fadeIn 0.3s ease;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .inspector-header {
            display: flex; align-items: center; justify-content: space-between;
            margin-bottom: 12px; padding-bottom: 8px; border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        }

        .inspector-word { font-family: 'JetBrains Mono', monospace; font-size: 20px; font-weight: 800; color: #ffffff; }
        .inspector-translit { font-size: 13px; color: #38bdf8; font-style: italic; margin-left: 8px; }
        .inspector-lang-badge {
            font-size: 11px; background: rgba(56, 189, 248, 0.18); color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.4); padding: 2px 9px; border-radius: 9999px; font-weight: 700;
        }

        .inspector-grid {
            display: grid; grid-template-columns: 1fr 1fr; gap: 12px; font-size: 13px;
        }

        @media (max-width: 600px) { .inspector-grid { grid-template-columns: 1fr; } }

        .inspector-field {
            background: rgba(0, 0, 0, 0.35); border-radius: 10px; padding: 10px 14px;
            border: 1px solid rgba(255, 255, 255, 0.05);
        }

        .field-label {
            font-size: 11px; font-weight: 800; color: #64748b;
            text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px;
        }

        .field-value { color: #f8fafc; font-weight: 600; }

        .slang-cards { display: flex; flex-direction: column; gap: 10px; margin-bottom: 20px; }

        .slang-item {
            background: rgba(15, 23, 42, 0.5); border-left: 4px solid var(--status-danger);
            border-radius: 10px; padding: 12px 16px; border: 1px solid rgba(255, 255, 255, 0.05);
            border-left-width: 4px;
        }

        .slang-item.reliable-slang { border-left-color: var(--status-success); }
        .slang-term { font-size: 15px; font-weight: 800; color: #ffffff; }

        .slang-cat-badge {
            font-size: 10px; background: rgba(56, 189, 248, 0.15); color: #7dd3fc;
            padding: 2px 8px; border-radius: 9999px; text-transform: uppercase;
            font-weight: 800; margin-left: 8px;
        }

        .slang-gloss { font-size: 13px; color: #94a3b8; margin-top: 4px; }

        .faithfulness-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
        @media (max-width: 768px) { .faithfulness-grid { grid-template-columns: repeat(2, 1fr); } }

        .faith-stat {
            background: rgba(5, 8, 17, 0.6); border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 12px 10px; border-radius: 12px; text-align: center;
        }

        .faith-stat-val { font-family: 'JetBrains Mono', monospace; font-size: 17px; font-weight: 800; color: #38bdf8; }
        .faith-stat-lbl { font-size: 11px; color: var(--text-muted); margin-top: 2px; }
    </style>
</head>
<body>
    <div class="ambient-glow glow-1"></div>
    <div class="ambient-glow glow-2"></div>

    <div class="container">
        <header>
            <div class="top-status-bar">
                <div class="live-dot"></div>
                <span>VERITAS AI INTELLIGENCE LAB</span>
                <span style="color:rgba(255,255,255,0.3);">|</span>
                <span>ARGOS & GOOGLE NEURAL PIPELINE ACTIVE</span>
            </div>
            <h1>Explainable Multilingual Misinformation Detection</h1>
            <p class="subtitle">
                State-of-the-art linguistic verification and speech intelligence across <strong>English, Hindi, Telugu, and German</strong>. Inspect social media claims, translate text and German documents, and explore word-level explainability heatmaps.
            </p>

            <!-- Mode Navigation Switcher -->
            <div class="mode-nav">
                <button class="mode-btn active" id="btnModeSingle" onclick="switchMode('single')">
                    <span>📝 Single Claim Inspector & Speech</span>
                </button>
                <button class="mode-btn" id="btnModeTrans" onclick="switchMode('trans')">
                    <span>🌐 Live Multilingual Text Translator</span>
                </button>
                <button class="mode-btn" id="btnModeFile" onclick="switchMode('file')">
                    <span>📁 German File Upload & Translator</span>
                </button>
            </div>
        </header>

        <!-- VIEW 1: SINGLE CLAIM INSPECTOR -->
        <div id="viewSingleClaim" class="main-grid">
            <!-- Left Column: Input, Presets & Speech -->
            <div class="glass-card">
                <div class="card-header">
                    <div class="card-title">📝 Analyze Claim</div>
                    <span id="charCount" style="font-size:12px; color:var(--text-muted);">0 chars</span>
                </div>

                <div class="lang-tabs">
                    <button class="lang-btn active" onclick="filterLanguage('all', this)">All</button>
                    <button class="lang-btn" onclick="filterLanguage('hi', this)">Hindi (हिन्दी)</button>
                    <button class="lang-btn" onclick="filterLanguage('te', this)">Telugu (తెలుగు)</button>
                    <button class="lang-btn" onclick="filterLanguage('de', this)">German (Deutsch)</button>
                    <button class="lang-btn" onclick="filterLanguage('en', this)">English</button>
                </div>

                <div class="presets-label">
                    <span>Sample Intelligence Claims:</span>
                    <span id="exampleCount" style="color:#38bdf8;">18 available</span>
                </div>
                <div class="examples-scroll" id="examplesContainer"></div>

                <!-- Speech Voice Input Bar -->
                <div class="speech-bar">
                    <button class="btn-mic" id="btnMic" onclick="toggleVoiceInput('claim')">
                        <span id="micIcon">🎙️</span> <span id="micText">Voice Input (Speak)</span>
                    </button>
                    <button class="btn-speak" id="btnSpeakClaim" onclick="speakCurrentInput()">
                        <span>🔊 Read Aloud</span>
                    </button>
                </div>

                <!-- Translation Pipeline Toggle -->
                <div class="translation-toggle-bar">
                    <input type="checkbox" id="chkTranslateToEnglish" checked>
                    <label for="chkTranslateToEnglish" style="cursor:pointer; color:#e2e8f0;">
                        Translate to English for cross-lingual verification & dual heatmaps
                    </label>
                </div>

                <textarea id="claimInput" placeholder="Enter, paste, or click 'Voice Input' to speak naturally in Hindi, Telugu, German, or English..."></textarea>

                <button class="btn-analyze" id="btnAnalyze" onclick="analyzeClaim()">
                    <span>🚀 Inspect & Explain Claim</span>
                </button>
            </div>

            <!-- Right Column: Results & Interactive Heatmap -->
            <div class="glass-card" id="resultsCard">
                <div class="card-header">
                    <div class="card-title">🔍 Verification & Attribution</div>
                    <span id="statusTag" style="font-size:12px; color:var(--text-muted);">Awaiting input</span>
                </div>

                <div id="resultsBody">
                    <div class="result-empty">
                        <div style="font-size:48px; margin-bottom:14px;">🛡️</div>
                        <div style="font-family:'Outfit', sans-serif; font-size:17px; font-weight:700; color:#f8fafc; margin-bottom:6px;">Select a claim or use voice input to analyze</div>
                        <div style="font-size:13px; max-width:420px; margin:0 auto; color:#94a3b8;">Click on any word in the attribution heatmap to inspect its <strong>English translation, transliteration, meaning, and misinformation salience</strong>.</div>
                    </div>
                </div>
            </div>
        </div>

        <!-- VIEW 2: LIVE MULTILINGUAL TEXT TRANSLATOR -->
        <div id="viewTextTranslator" style="display:none;">
            <div class="glass-card">
                <div class="card-header">
                    <div class="card-title">🌐 Live Multilingual Text Translator</div>
                    <span style="font-size:12px; color:#38bdf8; font-weight:700;">Google & Argos Neural • Bidirectional Hindi • Telugu • German • English</span>
                </div>

                <div class="presets-label">Quick-try translation presets:</div>
                <div style="display:flex; gap:8px; margin-bottom:16px; flex-wrap:wrap;" id="transPresetsContainer">
                    <button class="lang-btn" onclick="setTranslateText('water', 'en', 'de')">💧 'water' ➔ German (Wasser)</button>
                    <button class="lang-btn" onclick="setTranslateText('How are you today?', 'en', 'de')">💬 'How are you today?' ➔ German</button>
                    <button class="lang-btn" onclick="setTranslateText('Drinking hot water with lemon is good for health', 'en', 'de')">🍋 'Drinking hot water...' ➔ German</button>
                    <button class="lang-btn" onclick="setTranslateText('water', 'en', 'hi')">💧 'water' ➔ Hindi (पानी)</button>
                    <button class="lang-btn" onclick="setTranslateText('water', 'en', 'te')">💧 'water' ➔ Telugu (నీరు)</button>
                    <button class="lang-btn" onclick="setTranslateText('सनसनीखेज भंडाफोड़: तुरंत शेयर करें!', 'hi', 'en')">🇮🇳 Hindi ➔ English</button>
                    <button class="lang-btn" onclick="setTranslateText('AUFGEDECKT: Die Lügenpresse verheimlicht das Wundermittel!', 'de', 'en')">🇩🇪 German ➔ English</button>
                </div>

                <div class="translator-container">
                    <!-- Source Pane -->
                    <div class="trans-box">
                        <div class="trans-bar-top">
                            <select class="select-lang" id="srcLangSelect" onchange="executeTranslation()">
                                <option value="auto" selected>🌐 Auto-Detect</option>
                                <option value="en">🇬🇧 English</option>
                                <option value="de">🇩🇪 German (Deutsch)</option>
                                <option value="hi">🇮🇳 Hindi (हिन्दी)</option>
                                <option value="te">🇮🇳 Telugu (తెలుగు)</option>
                            </select>
                            <div style="display:flex; gap:8px;">
                                <button class="btn-mic" id="btnMicTrans" onclick="toggleVoiceInput('trans')">
                                    <span>🎙️</span> <span id="micTransText">Speak</span>
                                </button>
                                <button class="btn-speak" onclick="speakText(document.getElementById('transInput').value, document.getElementById('srcLangSelect').value)">
                                    <span>🔊</span>
                                </button>
                            </div>
                        </div>
                        <textarea id="transInput" placeholder="Type, paste, or speak text here in Hindi, Telugu, German, or English..."></textarea>
                    </div>

                    <!-- Swap Button -->
                    <button class="btn-swap" onclick="swapLanguages()" title="Swap Languages">⇄</button>

                    <!-- Target Pane -->
                    <div class="trans-box">
                        <div class="trans-bar-top">
                            <select class="select-lang" id="tgtLangSelect" onchange="executeTranslation()">
                                <option value="en" selected>🇬🇧 English</option>
                                <option value="de">🇩🇪 German (Deutsch)</option>
                                <option value="hi">🇮🇳 Hindi (हिन्दी)</option>
                                <option value="te">🇮🇳 Telugu (తెలుగు)</option>
                            </select>
                            <div style="display:flex; gap:8px;">
                                <button class="btn-speak" onclick="speakText(document.getElementById('transOutput').innerText, document.getElementById('tgtLangSelect').value)">
                                    <span>🔊 Listen</span>
                                </button>
                                <button class="btn-speak" onclick="copyTranslation()">
                                    <span>📋 Copy</span>
                                </button>
                            </div>
                        </div>
                        <div class="trans-output-box" id="transOutput">Translation will appear here instantly...</div>
                    </div>
                </div>

                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:16px;">
                    <button class="btn-analyze" id="btnRunTranslate" onclick="executeTranslation()" style="max-width:280px;">
                        <span>🌐 Translate Now</span>
                    </button>
                    <div id="transEngineBadge" style="font-size:12px; color:#38bdf8; font-weight:700;"></div>
                </div>

                <!-- Translation Credibility & Slang Badge -->
                <div id="transCredibilityBox" style="display:none;"></div>
            </div>
        </div>

        <!-- VIEW 3: GERMAN FILE UPLOAD & DOCUMENT TRANSLATOR -->
        <div id="viewFileTranslator" style="display:none;">
            <div class="glass-card" style="margin-bottom:24px;">
                <div class="card-header">
                    <div class="card-title">📁 Upload German Document (.txt, .pdf, .csv, .json, .md)</div>
                    <span style="font-size:12px; color:#38bdf8; font-weight:700;">Automatic English Translation & Misinfo Audit</span>
                </div>

                <div class="presets-label">Quick-load sample German test files:</div>
                <div style="display:flex; gap:10px; margin-bottom:16px; flex-wrap:wrap;" id="sampleFilesContainer"></div>

                <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
                    <div class="dropzone-icon">📄</div>
                    <div class="dropzone-text">Click or Drag & Drop German Document Here</div>
                    <div class="dropzone-sub">Supports .TXT, .PDF, .CSV, .JSON, .MD files</div>
                    <input type="file" id="fileInput" style="display:none;" accept=".txt,.pdf,.csv,.json,.md" onchange="handleFileSelected(event)">
                </div>

                <div id="fileSelectedInfo" style="display:none;">
                    <div class="file-status-badge">
                        <span>✓ Loaded File: <strong id="selectedFileName">document.txt</strong></span>
                    </div>
                </div>

                <textarea id="fileRawTextInput" placeholder="Or paste full German text/article here directly for English translation & verification..." style="height:120px;"></textarea>

                <button class="btn-analyze" id="btnAnalyzeFile" onclick="analyzeDocument()">
                    <span>🌐 Translate to English & Verify Document</span>
                </button>
            </div>

            <!-- Document Results Section -->
            <div class="glass-card" id="docResultsCard" style="display:none;">
                <div class="card-header">
                    <div class="card-title">📑 Bilingual Document Translation & Credibility Audit</div>
                    <span id="docStatusTag" style="font-size:12px; color:var(--text-muted);">Completed</span>
                </div>

                <div id="docResultsBody"></div>
            </div>
        </div>
    </div>

    <script>
        let allExamples = [];
        let sampleGermanFiles = [];
        let currentLang = 'all';
        let currentExplanationData = null;
        let currentUploadedFile = null;

        // Speech Recognition Setup
        let recognition = null;
        let isRecording = false;
        let activeMicTarget = 'claim'; // 'claim' or 'trans'

        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (SpeechRecognition) {
            recognition = new SpeechRecognition();
            recognition.continuous = false;
            recognition.interimResults = true;

            recognition.onstart = function() {
                isRecording = true;
                if (activeMicTarget === 'claim') {
                    const btn = document.getElementById('btnMic');
                    btn.classList.add('recording');
                    document.getElementById('micText').innerText = `Listening in ${getLangLabel()}...`;
                } else {
                    const btn = document.getElementById('btnMicTrans');
                    btn.classList.add('recording');
                    document.getElementById('micTransText').innerText = `Listening...`;
                }
            };

            recognition.onresult = function(event) {
                let transcript = '';
                for (let i = event.resultIndex; i < event.results.length; i++) {
                    transcript += event.results[i][0].transcript;
                }
                if (activeMicTarget === 'claim') {
                    document.getElementById('claimInput').value = transcript;
                    updateCharCount();
                } else {
                    document.getElementById('transInput').value = transcript;
                    executeTranslation();
                }
            };

            recognition.onerror = function(event) {
                console.error("Speech Recognition Error:", event.error);
                stopVoiceInput();
            };

            recognition.onend = function() {
                stopVoiceInput();
            };
        }

        function getLangLocale(langCode) {
            const l = langCode || currentLang;
            if (l === 'hi') return 'hi-IN';
            if (l === 'te') return 'te-IN';
            if (l === 'de') return 'de-DE';
            return 'en-US';
        }

        function getLangLabel() {
            if (currentLang === 'hi') return 'Hindi';
            if (currentLang === 'te') return 'Telugu';
            if (currentLang === 'de') return 'German';
            return 'English';
        }

        function toggleVoiceInput(target = 'claim') {
            if (!recognition) {
                alert("Speech recognition is not supported by your current browser. Please use Chrome, Edge, or Safari.");
                return;
            }
            activeMicTarget = target;
            if (isRecording) {
                recognition.stop();
            } else {
                const selLang = target === 'trans' ? document.getElementById('srcLangSelect').value : currentLang;
                recognition.lang = getLangLocale(selLang === 'auto' ? 'en' : selLang);
                recognition.start();
            }
        }

        function stopVoiceInput() {
            isRecording = false;
            const btn = document.getElementById('btnMic');
            if (btn) {
                btn.classList.remove('recording');
                document.getElementById('micText').innerText = 'Voice Input (Speak)';
            }
            const btnTrans = document.getElementById('btnMicTrans');
            if (btnTrans) {
                btnTrans.classList.remove('recording');
                document.getElementById('micTransText').innerText = 'Speak';
            }
        }

        function speakText(text, lang) {
            if (!window.speechSynthesis) return;
            window.speechSynthesis.cancel();

            const clean = text.replace(/[*_~`]/g, '');
            const utter = new SpeechSynthesisUtterance(clean);
            utter.lang = getLangLocale(lang);
            utter.rate = 0.95;

            window.speechSynthesis.speak(utter);
        }

        function speakCurrentInput() {
            const val = document.getElementById('claimInput').value.trim();
            if (val) speakText(val, getLangLocale());
        }

        // Translation Functions
        function setTranslateText(text, src, tgt) {
            document.getElementById('transInput').value = text;
            document.getElementById('srcLangSelect').value = src;
            document.getElementById('tgtLangSelect').value = tgt;
            executeTranslation();
        }

        function swapLanguages() {
            const src = document.getElementById('srcLangSelect');
            const tgt = document.getElementById('tgtLangSelect');
            const inText = document.getElementById('transInput');
            const outText = document.getElementById('transOutput');

            if (src.value !== 'auto') {
                const tempLang = src.value;
                src.value = tgt.value;
                tgt.value = tempLang;
            }

            const tempVal = inText.value;
            inText.value = outText.innerText !== 'Translation will appear here instantly...' ? outText.innerText : '';
            executeTranslation();
        }

        function copyTranslation() {
            const txt = document.getElementById('transOutput').innerText;
            if (txt && txt !== 'Translation will appear here instantly...') {
                navigator.clipboard.writeText(txt);
                alert('Copied translation to clipboard!');
            }
        }

        async function executeTranslation() {
            const text = document.getElementById('transInput').value.trim();
            const src = document.getElementById('srcLangSelect').value;
            const tgt = document.getElementById('tgtLangSelect').value;
            const outBox = document.getElementById('transOutput');
            const credBox = document.getElementById('transCredibilityBox');
            const badge = document.getElementById('transEngineBadge');

            if (!text) {
                outBox.innerText = 'Translation will appear here instantly...';
                credBox.style.display = 'none';
                if (badge) badge.innerText = '';
                return;
            }

            outBox.innerText = 'Translating...';

            try {
                const res = await fetch('/api/translate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text, source_lang: src, target_lang: tgt })
                });

                if (!res.ok) throw new Error('Translation failed');
                const data = await res.json();
                outBox.innerText = data.translated_text;

                if (badge) {
                    const engineLabel = data.engine === 'google_neural' ? '⚡ Google Neural' : (data.engine === 'argos_neural' ? '🛡️ Argos Neural' : '📖 Verified Lexicon');
                    badge.innerText = `Engine: ${engineLabel} | Conf: ${Math.round((data.confidence || 0.95) * 100)}%`;
                }

                // Slang & Misinformation Warning
                if (data.detected_slang && data.detected_slang.length > 0) {
                    let tagsHtml = data.detected_slang.map(s => `
                        <div class="slang-item ${s.polarity === 'reliable' ? 'reliable-slang' : ''}" style="margin-top:6px;">
                            <span class="slang-term">${s.term}</span>
                            <span class="slang-cat-badge">${s.category.replace(/_/g, ' ')}</span>
                            <div class="slang-gloss">${s.gloss}</div>
                        </div>
                    `).join('');

                    credBox.innerHTML = `
                        <div class="section-tag" style="margin-top:16px;">
                            <span>⚠️ Linguistic & Misinformation Alert (${data.detected_slang.length} Marker(s) Detected in Text)</span>
                        </div>
                        <div class="slang-cards">${tagsHtml}</div>
                    `;
                    credBox.style.display = 'block';
                } else {
                    credBox.innerHTML = `
                        <div style="font-size:12px; color:#10b981; margin-top:10px;">✓ No misinformation slang markers detected in this text.</div>
                    `;
                    credBox.style.display = 'block';
                }
            } catch (err) {
                outBox.innerText = 'Error: ' + err.message;
            }
        }

        document.getElementById('transInput').addEventListener('input', () => {
            clearTimeout(window.transTimer);
            window.transTimer = setTimeout(executeTranslation, 350);
        });

        async function loadInitialData() {
            try {
                const res = await fetch('/api/examples');
                allExamples = await res.json();
                renderExamples();

                const fRes = await fetch('/api/sample-files');
                sampleGermanFiles = await fRes.json();
                renderSampleFiles();
            } catch (err) {
                console.error("Failed to load initial data", err);
            }
        }

        function switchMode(mode) {
            const btnSingle = document.getElementById('btnModeSingle');
            const btnTrans = document.getElementById('btnModeTrans');
            const btnFile = document.getElementById('btnModeFile');
            
            const viewSingle = document.getElementById('viewSingleClaim');
            const viewTrans = document.getElementById('viewTextTranslator');
            const viewFile = document.getElementById('viewFileTranslator');

            btnSingle.classList.remove('active');
            btnTrans.classList.remove('active');
            btnFile.classList.remove('active');

            viewSingle.style.display = 'none';
            viewTrans.style.display = 'none';
            viewFile.style.display = 'none';

            if (mode === 'single') {
                btnSingle.classList.add('active');
                viewSingle.style.display = 'grid';
            } else if (mode === 'trans') {
                btnTrans.classList.add('active');
                viewTrans.style.display = 'block';
            } else {
                btnFile.classList.add('active');
                viewFile.style.display = 'block';
            }
        }

        function renderSampleFiles() {
            const container = document.getElementById('sampleFilesContainer');
            container.innerHTML = '';
            sampleGermanFiles.forEach((sf, i) => {
                const btn = document.createElement('button');
                btn.className = 'lang-btn';
                btn.innerHTML = `🇩🇪 ${sf.title}`;
                btn.onclick = () => {
                    document.getElementById('fileRawTextInput').value = sf.content;
                    document.getElementById('selectedFileName').innerText = sf.filename;
                    document.getElementById('fileSelectedInfo').style.display = 'block';
                    analyzeDocument();
                };
                container.appendChild(btn);
            });
        }

        function handleFileSelected(e) {
            const file = e.target.files[0];
            if (!file) return;
            currentUploadedFile = file;
            document.getElementById('selectedFileName').innerText = file.name;
            document.getElementById('fileSelectedInfo').style.display = 'block';

            if (file.name.endsWith('.txt') || file.name.endsWith('.md')) {
                const reader = new FileReader();
                reader.onload = function(evt) {
                    document.getElementById('fileRawTextInput').value = evt.target.result;
                };
                reader.readAsText(file);
            }
        }

        const dropzone = document.getElementById('dropzone');
        dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
        dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                document.getElementById('fileInput').files = e.dataTransfer.files;
                handleFileSelected({ target: { files: e.dataTransfer.files } });
            }
        });

        async function analyzeDocument() {
            const btn = document.getElementById('btnAnalyzeFile');
            const rawText = document.getElementById('fileRawTextInput').value.trim();
            const docCard = document.getElementById('docResultsCard');

            btn.disabled = true;
            btn.innerHTML = '<span>⏳ Translating German to English & auditing claims...</span>';

            const formData = new FormData();
            if (currentUploadedFile) {
                formData.append('file', currentUploadedFile);
            } else if (rawText) {
                formData.append('raw_text', rawText);
                formData.append('filename', 'german_article.txt');
            } else {
                alert('Please upload a file or paste German text.');
                btn.disabled = false;
                btn.innerHTML = '<span>🌐 Translate to English & Verify Document</span>';
                return;
            }

            try {
                const res = await fetch('/api/upload-file', { method: 'POST', body: formData });
                if (!res.ok) throw new Error('Document translation failed');
                const data = await res.json();
                renderDocumentResults(data);
                docCard.style.display = 'block';
                docCard.scrollIntoView({ behavior: 'smooth' });
            } catch (err) {
                alert('Error: ' + err.message);
            } finally {
                btn.disabled = false;
                btn.innerHTML = '<span>🌐 Translate to English & Verify Document</span>';
            }
        }

        function renderDocumentResults(data) {
            const body = document.getElementById('docResultsBody');
            const isMisinfo = data.overall_label === 'misinformation';
            const bannerClass = isMisinfo ? 'misinformation' : 'reliable';
            const riskPct = Math.round(data.overall_risk_score * 100);

            let rowsHtml = '';
            data.sentences.forEach(s => {
                const sMis = s.label === 'misinformation';
                const tagColor = sMis ? '#f43f5e' : '#10b981';
                rowsHtml += `
                    <div class="sentence-row" style="border-left: 4px solid ${tagColor};">
                        <div class="sentence-header">
                            <span>SENTENCE #${s.sentence_num}</span>
                            <div>
                                <button class="btn-speak" style="padding:2px 8px; font-size:10px; margin-right:8px;" onclick="speakText('${s.translated_english.replace(/'/g, "\\'")}', 'en-US')">🔊 Speak English</button>
                                <button class="btn-speak" style="padding:2px 8px; font-size:10px; margin-right:8px;" onclick="speakText('${s.original_german.replace(/'/g, "\\'")}', 'de-DE')">🔊 Speak German</button>
                                <span style="color:${tagColor}; font-weight:800;">${s.label.toUpperCase()} (${Math.round(s.risk_score * 100)}% Risk)</span>
                            </div>
                        </div>
                        <div class="sentence-german">🇩🇪 Original: ${s.original_german}</div>
                        <div class="sentence-english">🇬🇧 Translation: ${s.translated_english}</div>
                        <div style="font-size:12px; color:#94a3b8; margin-top:4px;">${s.summary}</div>
                    </div>
                `;
            });

            let slangHtml = '';
            if (data.slang_summary && data.slang_summary.length > 0) {
                data.slang_summary.forEach(m => {
                    const isRel = m.polarity === 'reliable';
                    slangHtml += `
                        <div class="slang-item ${isRel ? 'reliable-slang' : ''}">
                            <div>
                                <span class="slang-term">${m.term}</span>
                                <button class="btn-speak" style="padding:2px 6px; font-size:10px; margin-left:6px;" onclick="speakText('${m.term.replace(/'/g, "\\'")}', 'de-DE')">🔊</button>
                                <span class="slang-cat-badge">${m.category.replace(/_/g, ' ')}</span>
                            </div>
                            <div class="slang-gloss">${m.gloss}</div>
                        </div>
                    `;
                });
            } else {
                slangHtml = '<div style="color:var(--text-muted); font-size:13px;">No explicit fake news slang markers identified in this document.</div>';
            }

            body.innerHTML = `
                <div class="verdict-banner ${bannerClass}">
                    <div>
                        <div class="verdict-title">Overall Assessment: ${data.overall_label}</div>
                        <div style="font-size:13px; opacity:0.9; margin-top:2px;">
                            Audited ${data.sentence_count} sentence(s) in "${data.filename}".
                        </div>
                    </div>
                    <div style="font-size:24px; font-weight:900; font-family:'JetBrains Mono', monospace;">
                        ${riskPct}% Risk
                    </div>
                </div>

                <!-- Dual-Pane Side by Side -->
                <div class="dual-pane">
                    <div class="pane-box">
                        <div class="pane-title">
                            <span>🇩🇪 Original German Document</span>
                            <button class="btn-speak" style="padding:2px 8px; font-size:11px;" onclick="speakText(document.getElementById('docGermanFull').innerText, 'de-DE')">🔊 Listen German</button>
                        </div>
                        <div class="pane-content" id="docGermanFull">${data.original_full_text}</div>
                    </div>
                    <div class="pane-box">
                        <div class="pane-title">
                            <span>🇬🇧 Full English Translation</span>
                            <button class="btn-speak" style="padding:2px 8px; font-size:11px;" onclick="speakText(document.getElementById('docEngFull').innerText, 'en-US')">🔊 Listen English</button>
                        </div>
                        <div class="pane-content" id="docEngFull" style="color:#38bdf8;">${data.translated_document}</div>
                    </div>
                </div>

                <div style="margin-bottom:20px;">
                    <div class="section-tag">
                        <span>Sentence-by-Sentence Breakdown & Verification</span>
                    </div>
                    ${rowsHtml}
                </div>

                <div>
                    <div class="section-tag">
                        <span>Extracted German Rhetorical & Slang Triggers (${data.slang_summary.length})</span>
                    </div>
                    <div class="slang-cards">
                        ${slangHtml}
                    </div>
                </div>
            `;
        }

        function filterLanguage(lang, btn) {
            currentLang = lang;
            document.querySelectorAll('.lang-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            renderExamples();
        }

        function renderExamples() {
            const container = document.getElementById('examplesContainer');
            container.innerHTML = '';
            const filtered = currentLang === 'all' 
                ? allExamples 
                : allExamples.filter(e => e.language === currentLang);

            document.getElementById('exampleCount').innerText = `${filtered.length} available`;

            filtered.forEach(ex => {
                const div = document.createElement('div');
                div.className = 'example-chip';
                div.innerHTML = `
                    <div class="chip-meta">
                        <span class="chip-title">[${ex.language.toUpperCase()}] ${ex.title}</span>
                        <span class="chip-category">${ex.category || 'General'}</span>
                    </div>
                    <div>${ex.text}</div>
                `;
                div.onclick = () => {
                    document.getElementById('claimInput').value = ex.text;
                    updateCharCount();
                    analyzeClaim();
                };
                container.appendChild(div);
            });
        }

        function updateCharCount() {
            const val = document.getElementById('claimInput').value;
            document.getElementById('charCount').innerText = `${val.length} chars`;
        }

        document.getElementById('claimInput').addEventListener('input', updateCharCount);

        async function analyzeClaim() {
            const text = document.getElementById('claimInput').value.trim();
            if (!text) return;

            const btn = document.getElementById('btnAnalyze');
            const statusTag = document.getElementById('statusTag');
            const translateToggle = document.getElementById('chkTranslateToEnglish').checked;

            btn.disabled = true;
            btn.innerHTML = '<span>⏳ Analyzing text & attributions...</span>';
            statusTag.innerText = 'Processing...';

            try {
                const res = await fetch('/api/explain', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        text,
                        language: currentLang === 'all' ? null : currentLang,
                        translate_to_english: translateToggle
                    })
                });

                if (!res.ok) throw new Error('Analysis failed');

                const data = await res.json();
                currentExplanationData = data;
                renderResults(data);
                statusTag.innerText = 'Analysis Complete';
            } catch (err) {
                alert('Error analyzing claim: ' + err.message);
                statusTag.innerText = 'Error';
            } finally {
                btn.disabled = false;
                btn.innerHTML = '<span>🚀 Inspect & Explain Claim</span>';
            }
        }

        function selectWord(idx) {
            if (!currentExplanationData || !currentExplanationData.token_attributions[idx]) return;

            document.querySelectorAll('.token-tag').forEach((el, i) => {
                if (i === idx) el.classList.add('selected-token');
                else el.classList.remove('selected-token');
            });

            const t = currentExplanationData.token_attributions[idx];
            const m = t.meaning_info || {};
            const score = t.score || 0;
            const isPushingMisinfo = score > 0;

            const inspectorBox = document.getElementById('wordInspectorBox');
            if (!inspectorBox) return;

            inspectorBox.innerHTML = `
                <div class="inspector-header">
                    <div>
                        <span class="inspector-word">${t.token}</span>
                        ${m.transliteration && m.transliteration !== t.token ? `<span class="inspector-translit">/${m.transliteration}/</span>` : ''}
                        <button class="btn-speak" style="margin-left:8px; padding:3px 10px; font-size:11px;" onclick="speakText('${t.token.replace(/'/g, "\\'")}', '${getLangLocale()}')">🔊 Pronounce</button>
                    </div>
                    <span class="inspector-lang-badge">${m.language || 'Multilingual'}</span>
                </div>
                <div class="inspector-grid">
                    <div class="inspector-field">
                        <div class="field-label">📖 English Translation / Meaning</div>
                        <div class="field-value">${m.translation || t.token}</div>
                    </div>
                    <div class="inspector-field">
                        <div class="field-label">⚖️ Model Salience Impact</div>
                        <div class="field-value" style="color:${isPushingMisinfo ? '#f43f5e' : '#10b981'}; font-family:'JetBrains Mono', monospace; font-weight:800;">
                            ${score > 0 ? '+' : ''}${score.toFixed(3)} (${isPushingMisinfo ? 'Pushes toward MISINFORMATION' : 'Pushes toward RELIABLE'})
                        </div>
                    </div>
                    <div class="inspector-field" style="grid-column: span 2;">
                        <div class="field-label">💡 Linguistic & Misinformation Context</div>
                        <div class="field-value">${m.meaning || m.role || 'Contextual lexical term evaluated by the classifier.'}</div>
                    </div>
                </div>
            `;
            inspectorBox.style.display = 'block';
        }

        function renderResults(data) {
            const body = document.getElementById('resultsBody');
            const isMisinfo = data.label === 'misinformation';
            const bannerClass = isMisinfo ? 'misinformation' : 'reliable';
            const riskPct = Math.round(data.misinformation_risk_score * 100);
            const confPct = Math.round(data.confidence * 100);

            // 1. Original Heatmap tokens
            let tokensHtml = '';
            data.token_attributions.forEach((t, idx) => {
                const w = t.normalized_weight || 0;
                let bg, color;
                if (w > 0.05) {
                    const alpha = Math.min(Math.abs(w) * 0.75 + 0.15, 0.9);
                    bg = `rgba(244, 63, 94, ${alpha})`;
                    color = alpha > 0.45 ? '#ffffff' : '#fecdd3';
                } else if (w < -0.05) {
                    const alpha = Math.min(Math.abs(w) * 0.75 + 0.15, 0.9);
                    bg = `rgba(16, 185, 129, ${alpha})`;
                    color = alpha > 0.45 ? '#ffffff' : '#a7f3d0';
                } else {
                    bg = 'rgba(255, 255, 255, 0.06)';
                    color = '#94a3b8';
                }

                const transPreview = t.meaning_info && t.meaning_info.translation ? ` | English: "${t.meaning_info.translation}"` : '';
                tokensHtml += `<span class="token-tag" onclick="selectWord(${idx})" style="background:${bg}; color:${color};" title="Click to inspect & pronounce: ${t.token}${transPreview}">${t.token}</span> `;
            });

            // 2. Cross-Lingual Translated Heatmap (if translated)
            let transHeatmapHtml = '';
            if (data.is_translated && data.translated_attributions && data.translated_attributions.length > 0) {
                let transTokensHtml = '';
                data.translated_attributions.forEach((t) => {
                    const w = t.normalized_weight || 0;
                    let bg, color;
                    if (w > 0.05) {
                        const alpha = Math.min(Math.abs(w) * 0.75 + 0.15, 0.9);
                        bg = `rgba(244, 63, 94, ${alpha})`;
                        color = alpha > 0.45 ? '#ffffff' : '#fecdd3';
                    } else if (w < -0.05) {
                        const alpha = Math.min(Math.abs(w) * 0.75 + 0.15, 0.9);
                        bg = `rgba(16, 185, 129, ${alpha})`;
                        color = alpha > 0.45 ? '#ffffff' : '#a7f3d0';
                    } else {
                        bg = 'rgba(255, 255, 255, 0.06)';
                        color = '#94a3b8';
                    }
                    transTokensHtml += `<span class="token-tag" style="background:${bg}; color:${color}; cursor:default;">${t.token}</span> `;
                });

                transHeatmapHtml = `
                    <div class="translated-claim-card">
                        <div class="translated-claim-header">
                            <span>🌐 Cross-Lingual English Translation (via ${data.translation_engine || 'neural'} • ${Math.round((data.translation_confidence || 0.95) * 100)}% Conf)</span>
                            <button class="btn-speak" style="padding:2px 8px; font-size:11px;" onclick="speakText('${data.translated_text.replace(/'/g, "\\'")}', 'en-US')">🔊 Speak</button>
                        </div>
                        <div style="font-size:14px; font-weight:600; color:#e2e8f0; margin-bottom:10px;">${data.translated_text}</div>
                        <div class="section-tag" style="margin-bottom:6px;">
                            <span>Cross-Lingual Token Attribution (English)</span>
                        </div>
                        <div class="heatmap-content" style="font-size:14px; line-height:2.2;">
                            ${transTokensHtml}
                        </div>
                    </div>
                `;
            }

            // Slang items
            let slangHtml = '';
            if (data.slang_matches && data.slang_matches.length > 0) {
                data.slang_matches.forEach(m => {
                    const isRel = m.polarity === 'reliable';
                    slangHtml += `
                        <div class="slang-item ${isRel ? 'reliable-slang' : ''}">
                            <div>
                                <span class="slang-term">${m.term}</span>
                                <button class="btn-speak" style="padding:2px 6px; font-size:10px; margin-left:6px;" onclick="speakText('${m.term.replace(/'/g, "\\'")}', '${getLangLocale()}')">🔊</button>
                                <span class="slang-cat-badge">${m.category.replace(/_/g, ' ')}</span>
                            </div>
                            <div class="slang-gloss">${m.gloss}</div>
                        </div>
                    `;
                });
            } else {
                slangHtml = '<div style="color:var(--text-muted); font-size:13px;">No explicit trigger slang terms matched. Classification relied on subword N-gram features.</div>';
            }

            const faith = data.faithfulness || {};
            const d1 = faith.deletion_drop_top_1 !== undefined ? (faith.deletion_drop_top_1 > 0 ? '+' : '') + faith.deletion_drop_top_1.toFixed(3) : 'N/A';
            const d3 = faith.deletion_drop_top_3 !== undefined ? (faith.deletion_drop_top_3 > 0 ? '+' : '') + faith.deletion_drop_top_3.toFixed(3) : 'N/A';
            const dTrans = faith.translated_deletion_drop_top_3 !== undefined ? (faith.translated_deletion_drop_top_3 > 0 ? '+' : '') + faith.translated_deletion_drop_top_3.toFixed(3) : 'N/A';
            const suffTrans = faith.translated_sufficiency_top_3 !== undefined ? faith.translated_sufficiency_top_3.toFixed(3) : 'N/A';

            body.innerHTML = `
                <div class="verdict-banner ${bannerClass}">
                    <div>
                        <div class="verdict-title">${data.label}</div>
                        <div style="font-size:13px; opacity:0.95; margin-top:2px;">
                            ${data.summary}
                        </div>
                    </div>
                    <div style="display:flex; align-items:center; gap:12px;">
                        <button class="btn-speak" onclick="speakText('${data.summary.replace(/'/g, "\\'")}', 'en-US')">🔊 Speak Rationale</button>
                        <div style="font-size:24px; font-weight:900; font-family:'JetBrains Mono', monospace;">
                            ${confPct}%
                        </div>
                    </div>
                </div>

                <div class="risk-gauge-container">
                    <div class="risk-labels">
                        <span>Misinformation Risk Index</span>
                        <span style="color:${isMisinfo ? '#f43f5e' : '#10b981'}; font-family:'JetBrains Mono', monospace;">${riskPct}% Risk</span>
                    </div>
                    <div class="progress-track">
                        <div class="progress-fill" style="width:${riskPct}%; background:${isMisinfo ? 'linear-gradient(90deg, #f59e0b, #f43f5e)' : 'linear-gradient(90deg, #06b6d4, #10b981)'};"></div>
                    </div>
                </div>

                ${transHeatmapHtml}

                <div class="heatmap-box">
                    <div class="section-tag">
                        <span>Original Token Attribution Heatmap</span>
                        <span class="interactive-hint">👆 Click any word for English translation & audio pronunciation</span>
                    </div>
                    <div class="heatmap-content">
                        ${tokensHtml}
                    </div>
                </div>

                <!-- Word Inspector Card -->
                <div class="inspector-panel" id="wordInspectorBox" style="display:none;"></div>

                <div style="margin-bottom:20px;">
                    <div class="section-tag">
                        <span>Native Slang & Colloquial Triggers (${data.slang_matches.length})</span>
                    </div>
                    <div class="slang-cards">
                        ${slangHtml}
                    </div>
                </div>

                <div>
                    <div class="section-tag">
                        <span>Explanation Faithfulness & Sufficiency Metrics</span>
                    </div>
                    <div class="faithfulness-grid">
                        <div class="faith-stat">
                            <div class="faith-stat-val">${d1}</div>
                            <div class="faith-stat-lbl">Top-1 Drop (Orig)</div>
                        </div>
                        <div class="faith-stat">
                            <div class="faith-stat-val">${d3}</div>
                            <div class="faith-stat-lbl">Top-3 Drop (Orig)</div>
                        </div>
                        <div class="faith-stat">
                            <div class="faith-stat-val">${dTrans}</div>
                            <div class="faith-stat-lbl">Top-3 Drop (Trans)</div>
                        </div>
                        <div class="faith-stat">
                            <div class="faith-stat-val">${suffTrans}</div>
                            <div class="faith-stat-lbl">Sufficiency (Trans)</div>
                        </div>
                    </div>
                </div>
            `;

            if (data.token_attributions.length > 0) {
                let maxIdx = 0;
                let maxSalience = -1;
                data.token_attributions.forEach((t, i) => {
                    if (Math.abs(t.attribution) > maxSalience) {
                        maxSalience = Math.abs(t.attribution);
                        maxIdx = i;
                    }
                });
                selectWord(maxIdx);
            }
        }

        // Initialize on load
        loadInitialData();
    </script>
</body>
</html>
    """


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8080)
