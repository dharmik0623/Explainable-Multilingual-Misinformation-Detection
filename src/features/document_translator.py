"""Document parsing and German-to-English / Multilingual translation engine."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from pypdf import PdfReader

from src.data.normalizer import normalize_text
from src.features.slang_lexicons import match_slang_in_text
from src.features.translator import lookup_token_meaning

# High-coverage German-to-English translation lexicon (vocabularies, phrases, compounds, grammar markers)
GERMAN_ENGLISH_LEXICON: Dict[str, str] = {
    # Pronouns, Conjunctions & Articles
    "die": "the", "der": "the", "das": "the", "den": "the", "dem": "the", "des": "of the",
    "ein": "a", "eine": "a", "einen": "a", "einem": "a", "einer": "a", "eines": "of a",
    "und": "and", "oder": "or", "aber": "but", "dass": "that", "da": "as / because", "weil": "because",
    "wenn": "if / when", "als": "as / than", "wie": "how / like", "wo": "where", "wer": "who",
    "was": "what", "warum": "why", "mit": "with", "ohne": "without", "für": "for", "gegen": "against",
    "über": "about / over", "unter": "under", "vor": "before", "nach": "after / according to",
    "in": "in", "an": "at / on", "auf": "on", "aus": "from", "bei": "at / with", "zu": "to",
    "von": "from / by", "durch": "through / by", "ist": "is", "sind": "are", "war": "was",
    "waren": "were", "wird": "becomes / will", "werden": "will / become", "wurde": "was",
    "wurden": "were", "hat": "has", "haben": "have", "hatte": "had", "hatten": "had",
    "kann": "can", "können": "can", "muss": "must", "müssen": "must", "soll": "should",
    "sollen": "should", "will": "wants to", "wollen": "want to", "nicht": "not", "kein": "no",
    "keine": "no", "keinen": "no", "keinem": "no", "keiner": "no", "nichts": "nothing",
    "alle": "all", "jeder": "every / everyone", "viele": "many", "einige": "some",
    "dies": "this", "dieser": "this", "diese": "this / these", "dieses": "this",
    "sie": "they / she", "er": "he", "es": "it", "wir": "we", "ihr": "you all", "ich": "I", "du": "you",

    # Misinformation, Conspiracies & Social Media
    "aufgedeckt": "EXPOSED / UNCOVERED",
    "lügenpresse": "LYING PRESS",
    "systemmedien": "SYSTEM MEDIA (ESTABLISHMENT PRESS)",
    "mainstream-medien": "MAINSTREAM MEDIA",
    "staatsfunk": "STATE BROADCASTER",
    "gleichgeschaltet": "CO-OPTED / UNIFORMLY CONTROLLED",
    "zensiert": "CENSORED",
    "schlafschafe": "SHEEPLE (SLEEP-SHEEP)",
    "volksverräter": "TRAITORS OF THE PEOPLE",
    "verschwörung": "CONSPIRACY",
    "geheimplan": "SECRET PLAN",
    "hinter den kulissen": "BEHIND THE SCENES",
    "verheimlicht": "CONCEALED / KEPT SECRET",
    "totgeschwiegen": "HUSHED UP / SILENCED",
    "panikmache": "FEAR-MONGERING",
    "massenverblödung": "MASS STUPIFICATION",
    "sofort teilen": "SHARE IMMEDIATELY",
    "weiterleiten": "FORWARD",
    "bevor es gelöscht wird": "BEFORE IT IS DELETED",
    "unbedingt ansehen": "MUST WATCH",
    "aufwachen": "WAKE UP",
    "wundermittel": "MIRACLE CURE",
    "zwangsimpfung": "FORCED VACCINATION",
    "corona-diktatur": "CORONA DICTATORSHIP",
    "pharmalobby": "BIG PHARMA LOBBY",
    "great reset": "GREAT RESET CONSPIRACY",
    "chemtrails": "CHEMTRAILS",
    "klimalüge": "CLIMATE LIE",
    "gerüchteküche": "RUMOR MILL",
    "skandal": "SCANDAL",
    "verheimlichen": "conceal / hide",
    "gelöscht": "deleted",
    "teilen": "share",
    "wahrheit": "truth",
    "lüge": "lie",
    "lügen": "lies / to lie",
    "nachrichten": "news / messages",

    # Health, Science & Medicine
    "krebs": "cancer",
    "zitronensaft": "lemon juice",
    "backpulver": "baking soda",
    "heilen": "to cure / heal",
    "heilwirkung": "curative effect / healing property",
    "medizin": "medicine",
    "ärzte": "doctors / physicians",
    "krankheit": "disease / illness",
    "virus": "virus",
    "bakterien": "bacteria",
    "impfung": "vaccination / vaccine",
    "impfstoff": "vaccine",
    "immunsystem": "immune system",
    "kolloidales silber": "colloidal silver",
    "vitamine": "vitamins",
    "behandlung": "treatment",
    "studie": "study / research trial",
    "studien": "studies",
    "forschung": "research",
    "forscher": "researchers / scientists",
    "wissenschaftler": "scientists",
    "wissenschaft": "science",
    "wissenschaftlich": "scientific",
    "wissenschaftlichen": "scientific",
    "nachweis": "proof / clinical evidence",
    "beweis": "proof / evidence",
    "beweise": "evidence / proofs",
    "bestätigt": "confirmed",
    "bestätigen": "confirm",
    "widerlegt": "refuted / debunked",
    "widerlegen": "refute / debunk",
    "labor": "laboratory",
    "ergebnisse": "results / findings",

    # Institutions & Authorities
    "robert koch-institut": "Robert Koch Institute (RKI)",
    "rki": "Robert Koch Institute (RKI)",
    "onkologen": "oncologists / cancer specialists",
    "bundesministerium": "Federal Ministry",
    "bundesministerium für gesundheit": "Federal Ministry of Health",
    "gesundheitsministerium": "Ministry of Health",
    "umweltbundesamt": "Federal Environment Agency (UBA)",
    "deutscher wetterdienst": "German Weather Service (DWD)",
    "bundesbank": "German Federal Bank (Bundesbank)",
    "deutsche bundesbank": "Deutsche Bundesbank",
    "polizei": "police",
    "regierung": "government",
    "parlament": "parliament",
    "bundestag": "German Parliament (Bundestag)",
    "faktencheck": "Fact Check",
    "faktenchecker": "fact-checkers",
    "stellungnahme": "official statement",
    "offizielle stellungnahme": "official statement / press release",
    "bericht": "report",
    "berichte": "reports",
    "dpa": "German Press Agency (DPA)",
    "tagesschau": "Tagesschau (German Public News)",
    "peer-review": "peer-review",
    "peer-review-verfahren": "peer-review process",
    "evidenzbasiert": "evidence-based",

    # Environment, Tech & General
    "kondensstreifen": "condensation trails (contrails)",
    "eiskristallen": "ice crystals",
    "flugzeuge": "airplanes",
    "himmel": "sky",
    "wetter": "weather",
    "klima": "climate",
    "klimawandel": "climate change",
    "strahlung": "radiation",
    "mobilfunk": "mobile communications",
    "sendemasten": "cell towers / transmission masts",
    "vögel": "birds",
    "strom": "electricity",
    "bargeld": "cash",
    "geld": "money",
    "banken": "banks",
    "konto": "bank account",
    "abschaffung": "abolition / ban",
    "menschen": "people / humans",
    "bevölkerung": "population",
    "bürger": "citizens",
    "land": "country / state",
    "welt": "world",
    "global": "global",
    "gestern": "yesterday",
    "heute": "today",
    "morgen": "tomorrow",
    "immer": "always",
    "nie": "never",
    "oft": "often",
    "neu": "new",
    "neue": "new",
    "neuen": "new",
    "groß": "large / big",
    "große": "large / big",
    "klein": "small",
    "gut": "good",
    "schlecht": "bad",
    "wichtig": "important",
    "vorsicht": "caution / warning",
    "achtung": "warning / attention",
    "alarm": "alert / alarm",
    "gefahr": "danger",
    "gefährlich": "dangerous",
}


def parse_uploaded_file(file_bytes: bytes, filename: str) -> str:
    """Extract raw text content from uploaded files (.txt, .pdf, .csv, .json, .md)."""
    name_lower = filename.lower()

    if name_lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text = []
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                pages_text.append(extracted)
        return "\n\n".join(pages_text).strip()

    elif name_lower.endswith(".csv") or name_lower.endswith(".tsv"):
        sep = "\t" if name_lower.endswith(".tsv") else ","
        df = pd.read_csv(io.BytesIO(file_bytes), sep=sep)
        # Check if 'text' column exists
        text_cols = [c for c in df.columns if "text" in c.lower() or "claim" in c.lower() or "content" in c.lower()]
        if text_cols:
            return "\n\n".join(df[text_cols[0]].dropna().astype(str).tolist())
        else:
            # Join all rows as sentences
            return "\n\n".join(df.iloc[:, 0].dropna().astype(str).tolist())

    elif name_lower.endswith(".json"):
        data = json.loads(file_bytes.decode("utf-8", errors="replace"))
        if isinstance(data, list):
            texts = []
            for item in data:
                if isinstance(item, dict):
                    val = item.get("text") or item.get("claim") or item.get("content") or list(item.values())[0]
                    texts.append(str(val))
                else:
                    texts.append(str(item))
            return "\n\n".join(texts)
        elif isinstance(data, dict):
            return "\n\n".join(str(v) for v in data.values())
        return str(data)

    else:
        # Default plain text / markdown
        return file_bytes.decode("utf-8", errors="replace").strip()


def translate_german_sentence_to_english(german_sentence: str) -> str:
    """Translate German sentence into fluent English using comprehensive phrase and lexicon rules."""
    text = german_sentence.strip()
    if not text:
        return ""

    # Check for exact multi-word phrase matches first
    translated = text
    # Sort phrases by length descending to match longest phrases first
    multi_words = sorted([k for k in GERMAN_ENGLISH_LEXICON.keys() if " " in k], key=len, reverse=True)
    for phrase in multi_words:
        pattern = re.compile(re.escape(phrase), re.IGNORECASE)
        replacement = GERMAN_ENGLISH_LEXICON[phrase]
        translated = pattern.sub(replacement, translated)

    # Word-by-word translation for remaining words
    words = re.findall(r"[\w'-]+|[^\w\s]", translated)
    output_words = []

    for w in words:
        w_lower = w.lower()
        if re.match(r"^[^\w\s]+$", w):
            output_words.append(w)
        elif w_lower in GERMAN_ENGLISH_LEXICON:
            eng = GERMAN_ENGLISH_LEXICON[w_lower]
            # Preserve capitalization if original was capitalized
            if w.isupper():
                eng = eng.upper()
            elif w[0].isupper() and len(w) > 1:
                eng = eng.capitalize()
            output_words.append(eng)
        else:
            # Check if token is in glossary or keep original
            gloss = lookup_token_meaning(w, language="de")
            if gloss.get("translation") and gloss["translation"] != w:
                output_words.append(gloss["translation"])
            else:
                output_words.append(w)

    # Reconstruct sentence cleanly
    result = " ".join(output_words)
    # Fix punctuation spacing (e.g. "word ." -> "word.")
    result = re.sub(r"\s+([.,!?;:])", r"\1", result)
    result = re.sub(r"([(\[{])\s+", r"\1", result)
    result = re.sub(r"\s+([)\]}])", r"\1", result)
    return result


def analyze_and_translate_document(
    raw_text: str,
    explainer: Any,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse, translate, and analyze a document for misinformation across sentences."""
    clean_text = normalize_text(raw_text, preserve_case=True)
    
    # Split into sentences
    sentences = re.split(r"(?<=[.!?])\s+|\n\n+", clean_text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 3]

    if not sentences:
        return {
            "filename": filename or "untitled",
            "sentence_count": 0,
            "overall_label": "reliable",
            "overall_risk_score": 0.0,
            "translated_document": "",
            "sentences": [],
            "slang_summary": [],
        }

    sentence_analyses: List[Dict[str, Any]] = []
    translated_sentences: List[str] = []
    total_misinfo_risk = 0.0
    all_slang_matches: List[Dict[str, Any]] = []

    for idx, s in enumerate(sentences, 1):
        # Translate to English
        translated_en = translate_german_sentence_to_english(s)
        translated_sentences.append(translated_en)

        # Run explainability model
        exp = explainer.explain(s, language="de")
        risk = exp["misinformation_risk_score"]
        total_misinfo_risk += risk
        
        for m in exp.get("slang_matches", []):
            all_slang_matches.append({
                "sentence_num": idx,
                "term": m["term"],
                "category": m["category"],
                "gloss": m["gloss"],
                "polarity": m["polarity"],
            })

        sentence_analyses.append({
            "sentence_num": idx,
            "original_german": s,
            "translated_english": translated_en,
            "label": exp["label"],
            "confidence": exp["confidence"],
            "risk_score": round(risk, 4),
            "summary": exp["summary"],
            "slang_count": len(exp.get("slang_matches", [])),
            "top_tokens": [t["token"] for t in sorted(exp.get("token_attributions", []), key=lambda x: abs(x["attribution"]), reverse=True)[:3]],
        })

    avg_risk = total_misinfo_risk / len(sentences)
    overall_label = "misinformation" if avg_risk >= 0.5 or any(s["risk_score"] > 0.85 for s in sentence_analyses) else "reliable"

    # Deduplicate slang terms
    unique_slang = {}
    for sm in all_slang_matches:
        term = sm["term"].lower()
        if term not in unique_slang:
            unique_slang[term] = sm

    return {
        "filename": filename or "document.txt",
        "sentence_count": len(sentences),
        "overall_label": overall_label,
        "overall_risk_score": round(avg_risk, 4),
        "overall_confidence": round(avg_risk if overall_label == "misinformation" else (1.0 - avg_risk), 4),
        "original_full_text": clean_text,
        "translated_document": "\n\n".join(translated_sentences),
        "sentences": sentence_analyses,
        "slang_summary": list(unique_slang.values()),
    }
