"""Multilingual dictionary providing English translations, transliterations, and meanings for tokens.

Covers Hindi (hi), Telugu (te), German (de), and English (en) tokens, idioms, and slang.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

# Comprehensive token-level glossary for Hindi, Telugu, German, and English
MULTILINGUAL_GLOSSARY: Dict[str, Dict[str, str]] = {
    # ==================== HINDI TOKENS ====================
    "सनसनीखेज": {
        "transliteration": "sansanikhez",
        "language": "Hindi",
        "translation": "Sensational / Shocking",
        "meaning": "Designed to provoke strong emotional excitement, outrage, or shock.",
        "role": "Sensationalism trigger frequently used in clickbait and fake news headlines.",
    },
    "भंडाफोड़": {
        "transliteration": "bhandaphod",
        "language": "Hindi",
        "translation": "Big Expose / Bust / Unmasking",
        "meaning": "Colloquial term for dramatically revealing a supposed secret or scandal.",
        "role": "Conspiratorial expose marker used to bypass critical thinking.",
    },
    "गर्म": {
        "transliteration": "garm",
        "language": "Hindi",
        "translation": "Hot / Warm",
        "meaning": "Referring to temperature (hot water).",
        "role": "Common descriptor in alternative medicine and home remedy claims.",
    },
    "पानी": {
        "transliteration": "paani",
        "language": "Hindi",
        "translation": "Water",
        "meaning": "Water.",
        "role": "General vocabulary word.",
    },
    "नींबू": {
        "transliteration": "neembu",
        "language": "Hindi",
        "translation": "Lemon / Lime",
        "meaning": "Citrus fruit.",
        "role": "Frequent ingredient in miracle health and detoxification hoaxes.",
    },
    "हल्दी": {
        "transliteration": "haldi",
        "language": "Hindi",
        "translation": "Turmeric",
        "meaning": "Traditional spice with curcumin.",
        "role": "Often exaggerated as an absolute cure for severe diseases in viral forwards.",
    },
    "मिलाकर": {
        "transliteration": "milaakar",
        "language": "Hindi",
        "translation": "By mixing / combined",
        "meaning": "Conjunctive participle indicating combining ingredients.",
        "role": "Structural recipe connective.",
    },
    "पीने": {
        "transliteration": "peene",
        "language": "Hindi",
        "translation": "Drinking",
        "meaning": "Consuming liquids.",
        "role": "Action verb in dietary advice.",
    },
    "कैंसर": {
        "transliteration": "cancer",
        "language": "Hindi",
        "translation": "Cancer",
        "meaning": "Malignant disease.",
        "role": "High-stakes medical term frequently targeted by fraudulent cure peddlers.",
    },
    "चमत्कारी": {
        "transliteration": "chamatkari",
        "language": "Hindi",
        "translation": "Miraculous / Magical",
        "meaning": "Possessing supernatural or inexplicable curative powers.",
        "role": "Pseudoscience red flag asserting unrealistic cures without scientific trials.",
    },
    "इलाज": {
        "transliteration": "ilaaj",
        "language": "Hindi",
        "translation": "Cure / Medical Treatment",
        "meaning": "Remedy or clinical therapy.",
        "role": "Target medical claim term.",
    },
    "गारंटी": {
        "transliteration": "guarantee",
        "language": "Hindi",
        "translation": "Guarantee / Certainty",
        "meaning": "Absolute assurance of outcome.",
        "role": "Spurious certainty marker common in commercial and health scams.",
    },
    "गोदी": {
        "transliteration": "godi",
        "language": "Hindi",
        "translation": "Lap / Co-opted",
        "meaning": "Part of polemical slang 'Godi Media' (lapdog media).",
        "role": "Polarizing partisan slang discrediting mainstream journalism.",
    },
    "मीडिया": {
        "transliteration": "media",
        "language": "Hindi",
        "translation": "Media / Press",
        "meaning": "Journalistic news apparatus.",
        "role": "Subject of distrust narratives.",
    },
    "सच": {
        "transliteration": "sach",
        "language": "Hindi",
        "translation": "Truth / Fact",
        "meaning": "Factual reality.",
        "role": "Used rhetorically in viral claims ('viral truth') to project authenticity.",
    },
    "छुपा": {
        "transliteration": "chhupa",
        "language": "Hindi",
        "translation": "Hiding / Concealing",
        "meaning": "Deliberately concealing information.",
        "role": "Classic conspiracy trope isolating readers from official sources.",
    },
    "तुरंत": {
        "transliteration": "turant",
        "language": "Hindi",
        "translation": "Immediately / Instantly",
        "meaning": "Without any delay.",
        "role": "Urgency trigger exploiting urgency to compel fast social shares.",
    },
    "शेयर": {
        "transliteration": "share",
        "language": "Hindi",
        "translation": "Share / Broadcast",
        "meaning": "Distribute on social media.",
        "role": "Call to action for viral amplification.",
    },
    "करें": {
        "transliteration": "karein",
        "language": "Hindi",
        "translation": "Do / Please do",
        "meaning": "Imperative verb form.",
        "role": "Call to action grammatical suffix.",
    },
    "प्रेस": {
        "transliteration": "press",
        "language": "Hindi",
        "translation": "Press",
        "meaning": "Press / Journalistic agency.",
        "role": "Part of official agency names.",
    },
    "सूचना": {
        "transliteration": "soochna",
        "language": "Hindi",
        "translation": "Information",
        "meaning": "News or official notification.",
        "role": "Official communications descriptor.",
    },
    "ब्यूरो": {
        "transliteration": "bureau",
        "language": "Hindi",
        "translation": "Bureau",
        "meaning": "Government bureau or official office.",
        "role": "Institutional credibility marker.",
    },
    "पीआईबी": {
        "transliteration": "PIB",
        "language": "Hindi",
        "translation": "Press Information Bureau (PIB)",
        "meaning": "Government of India's nodal agency for official dissemination and fact-checking.",
        "role": "High-confidence official verification marker.",
    },
    "तथ्य": {
        "transliteration": "tathya",
        "language": "Hindi",
        "translation": "Fact",
        "meaning": "Verifiable empirical fact.",
        "role": "Fact-checking discourse marker.",
    },
    "जांच": {
        "transliteration": "jaanch",
        "language": "Hindi",
        "translation": "Investigation / Check / Audit",
        "meaning": "Formal investigative verification.",
        "role": "Verification and debunking marker.",
    },
    "अनुसार": {
        "transliteration": "anusaar",
        "language": "Hindi",
        "translation": "According to",
        "meaning": "Attribution particle referencing a source.",
        "role": "Evidential citation marker.",
    },
    "फर्जी": {
        "transliteration": "farzi",
        "language": "Hindi",
        "translation": "Fake / Fraudulent",
        "meaning": "Counterfeit, non-genuine, or fabricated.",
        "role": "Fact-checker label describing debunked claims.",
    },
    "भ्रामक": {
        "transliteration": "bhraamak",
        "language": "Hindi",
        "translation": "Misleading / Deceptive",
        "meaning": "Information that creates a false impression.",
        "role": "Formal fact-checking classification.",
    },
    "स्वास्थ्य": {
        "transliteration": "swasthya",
        "language": "Hindi",
        "translation": "Health",
        "meaning": "Public health domain.",
        "role": "Institutional medical marker.",
    },
    "मंत्रालय": {
        "transliteration": "mantralaya",
        "language": "Hindi",
        "translation": "Ministry",
        "meaning": "Government ministry.",
        "role": "Authoritative governance source.",
    },
    "स्पष्ट": {
        "transliteration": "spasht",
        "language": "Hindi",
        "translation": "Clear / Clarified",
        "meaning": "Explicit and unambiguous clarification.",
        "role": "Clarification and debunking descriptor.",
    },
    "अफवाह": {
        "transliteration": "afwah",
        "language": "Hindi",
        "translation": "Rumor / Unverified gossip",
        "meaning": "Unsubstantiated story circulating informally.",
        "role": "Vernacular rumor descriptor.",
    },
    "दुष्प्रचार": {
        "transliteration": "dushprachar",
        "language": "Hindi",
        "translation": "Malicious Propaganda / Disinformation",
        "meaning": "Deliberately deceitful campaign.",
        "role": "Disinformation terminology.",
    },
    "साजिश": {
        "transliteration": "saajish",
        "language": "Hindi",
        "translation": "Conspiracy / Plot",
        "meaning": "Secret sinister plan.",
        "role": "Conspiracy theory trigger.",
    },
    "अंधभक्त": {
        "transliteration": "andhabhakt",
        "language": "Hindi",
        "translation": "Blind partisan devotee",
        "meaning": "Derogatory political slang denoting uncritical followers.",
        "role": "Political polarization trigger.",
    },
    "फ्री": {
        "transliteration": "free",
        "language": "Hindi",
        "translation": "Free / Gratuitous",
        "meaning": "At zero cost.",
        "role": "Phishing lure marker.",
    },
    "रिचार्ज": {
        "transliteration": "recharge",
        "language": "Hindi",
        "translation": "Mobile Recharge / Top-up",
        "meaning": "Telecom credit top-up.",
        "role": "Financial scam keyword.",
    },

    # ==================== TELUGU TOKENS ====================
    "సంచలనం": {
        "transliteration": "sanchalanam",
        "language": "Telugu",
        "translation": "Sensation / Shocking Sensation",
        "meaning": "Sensational, explosive, or emotionally provocative news event.",
        "role": "Clickbait sensationalism trigger used to capture attention.",
    },
    "బట్టబయలు": {
        "transliteration": "battabayalu",
        "language": "Telugu",
        "translation": "Exposed / Laid Bare / Uncovered",
        "meaning": "Idiomatic term for completely revealing a hidden conspiracy or secret.",
        "role": "Conspiratorial expose marker.",
    },
    "వేడి": {
        "transliteration": "vedi",
        "language": "Telugu",
        "translation": "Hot / Warm",
        "meaning": "High temperature.",
        "role": "Ingredient descriptor in alternative remedy claims.",
    },
    "నీళ్లలో": {
        "transliteration": "neellalo",
        "language": "Telugu",
        "translation": "In water",
        "meaning": "Locative form of water (neellu).",
        "role": "General vocabulary word.",
    },
    "నిమ్మరసం": {
        "transliteration": "nimmarasam",
        "language": "Telugu",
        "translation": "Lemon juice",
        "meaning": "Juice extracted from lemons.",
        "role": "Common element in miracle detox/cure hoaxes.",
    },
    "పసుపు": {
        "transliteration": "pasupu",
        "language": "Telugu",
        "translation": "Turmeric",
        "meaning": "Traditional spice with antimicrobial qualities.",
        "role": "Frequently exaggerated into a cure-all in viral posts.",
    },
    "కలిపి": {
        "transliteration": "kalipi",
        "language": "Telugu",
        "translation": "Having mixed / combined",
        "meaning": "Participle for mixing items.",
        "role": "Connective verb.",
    },
    "తాగితే": {
        "transliteration": "taagite",
        "language": "Telugu",
        "translation": "If drunk / consumed",
        "meaning": "Conditional verb form for drinking.",
        "role": "Instructional condition in remedy claims.",
    },
    "క్యాన్సర్": {
        "transliteration": "cancer",
        "language": "Telugu",
        "translation": "Cancer",
        "meaning": "Malignant disease.",
        "role": "Critical medical disease term.",
    },
    "పూర్తిగా": {
        "transliteration": "poorthiga",
        "language": "Telugu",
        "translation": "Completely / Totally",
        "meaning": "100% totality without exception.",
        "role": "Hyperbolic certainty marker.",
    },
    "నయమవుతుంది": {
        "transliteration": "nayamavuthundi",
        "language": "Telugu",
        "translation": "Will be cured / healed",
        "meaning": "Future tense indicating complete recovery.",
        "role": "Unsubstantiated cure assertion.",
    },
    "ప్రభుత్వం": {
        "transliteration": "prabhutvam",
        "language": "Telugu",
        "translation": "Government / State",
        "meaning": "Governing administrative authority.",
        "role": "Institutional or conspiracy target.",
    },
    "దాచిపెట్టిన": {
        "transliteration": "dachipettina",
        "language": "Telugu",
        "translation": "Hidden / Concealed by",
        "meaning": "Intentionally kept from public knowledge.",
        "role": "Elite conspiracy narrative cue.",
    },
    "రహస్యం": {
        "transliteration": "rahasyam",
        "language": "Telugu",
        "translation": "Secret / Mystery",
        "meaning": "Confidential, hidden information.",
        "role": "Curiosity gap clickbait trigger.",
    },
    "ఇది": {
        "transliteration": "idi",
        "language": "Telugu",
        "translation": "This",
        "meaning": "Demonstrative pronoun.",
        "role": "Common grammatical word.",
    },
    "తక్షణమే": {
        "transliteration": "takshaname",
        "language": "Telugu",
        "translation": "Immediately / At this very moment",
        "meaning": "Without a moment's hesitation.",
        "role": "WhatsApp forward urgency trigger.",
    },
    "అందరికీ": {
        "transliteration": "andariki",
        "language": "Telugu",
        "translation": "To everyone / all people",
        "meaning": "Universal recipient pronoun.",
        "role": "Broadcast virality cue.",
    },
    "పంపండి": {
        "transliteration": "pampandi",
        "language": "Telugu",
        "translation": "Send / Forward please",
        "meaning": "Polite imperative to transmit a message.",
        "role": "Viral forwarding command.",
    },
    "వైద్యుల": {
        "transliteration": "vaidyula",
        "language": "Telugu",
        "translation": "Of doctors / physicians",
        "meaning": "Medical practitioners' professional consensus.",
        "role": "Credible scientific authority reference.",
    },
    "పరిశోధన": {
        "transliteration": "parishodhana",
        "language": "Telugu",
        "translation": "Research / Scientific Investigation",
        "meaning": "Systematic academic or clinical study.",
        "role": "Evidence-based discourse indicator.",
    },
    "నిపుణుల": {
        "transliteration": "nipunula",
        "language": "Telugu",
        "translation": "Of experts / specialists",
        "meaning": "Domain specialists with credentialed authority.",
        "role": "Expert validation citation.",
    },
    "వెల్లడి": {
        "transliteration": "velladi",
        "language": "Telugu",
        "translation": "Revelation / Clarification",
        "meaning": "Formal disclosure of factual findings.",
        "role": "Journalistic clarification marker.",
    },
    "ప్రకారం": {
        "transliteration": "prakaram",
        "language": "Telugu",
        "translation": "According to",
        "meaning": "Evidential attribution postposition.",
        "role": "Citation link to authoritative sources.",
    },
    "అధికారిక": {
        "transliteration": "adhikaarika",
        "language": "Telugu",
        "translation": "Official / Authorized",
        "meaning": "Issued by proper legal authority.",
        "role": "High-confidence factual marker.",
    },
    "ప్రకటన": {
        "transliteration": "prakatana",
        "language": "Telugu",
        "translation": "Announcement / Press release",
        "meaning": "Formal public declaration.",
        "role": "Official communication noun.",
    },
    "ఫ్యాక్ట్": {
        "transliteration": "fact",
        "language": "Telugu",
        "translation": "Fact",
        "meaning": "Fact-checking descriptor.",
        "role": "Verification terminology.",
    },
    "చెక్": {
        "transliteration": "check",
        "language": "Telugu",
        "translation": "Check / Verification",
        "meaning": "Verification methodology.",
        "role": "Verification terminology.",
    },
    "ధృవీకరించింది": {
        "transliteration": "dhruveekarinchindi",
        "language": "Telugu",
        "translation": "Confirmed / Authenticated / Verified",
        "meaning": "Formally validated against credible evidence.",
        "role": "Verification confirmation verb.",
    },
    "వదంతులు": {
        "transliteration": "vaddanthulu",
        "language": "Telugu",
        "translation": "Rumors / False stories",
        "meaning": "Vernacular Telugu term for viral unverified tales.",
        "role": "Misinformation marker.",
    },
    "దుష్ప్రచారం": {
        "transliteration": "dushpracharam",
        "language": "Telugu",
        "translation": "Malicious propaganda / disinformation",
        "meaning": "Deliberately harmful disinformation.",
        "role": "Propaganda terminology.",
    },
    "గుట్టు": {
        "transliteration": "guttu",
        "language": "Telugu",
        "translation": "Secret / Covert matter",
        "meaning": "Part of idiom 'Guttu Rattu' (exposing hidden secret).",
        "role": "Expose slang term.",
    },
    "రట్టు": {
        "transliteration": "rattu",
        "language": "Telugu",
        "translation": "Busted / Exposed publicly",
        "meaning": "Busting secrets openly in the public sphere.",
        "role": "Expose slang term.",
    },
    "అద్భుత": {
        "transliteration": "adbhuta",
        "language": "Telugu",
        "translation": "Miraculous / Wonderful",
        "meaning": "Extraordinary or miraculous quality.",
        "role": "Pseudoscience hype adjective.",
    },
    "ఔషధం": {
        "transliteration": "aushadham",
        "language": "Telugu",
        "translation": "Medicine / Remedy",
        "meaning": "Therapeutic drug or preparation.",
        "role": "Medical terminology.",
    },

    # ==================== GERMAN TOKENS ====================
    "aufgedeckt": {
        "transliteration": "aufgedeckt",
        "language": "German",
        "translation": "Exposed / Uncovered / Revealed",
        "meaning": "Participle claiming hidden secrets have been brought to light.",
        "role": "Sensationalist reveal trigger common in Querdenker media.",
    },
    "lügenpresse": {
        "transliteration": "luegenpresse",
        "language": "German",
        "translation": "Lying Press",
        "meaning": "Historically loaded pejorative attacking mainstream journalism as deceitful.",
        "role": "Extremist media-delegitimization slang.",
    },
    "systemmedien": {
        "transliteration": "systemmedien",
        "language": "German",
        "translation": "System Media / Establishment Press",
        "meaning": "Conspiratorial term alleging all major news outlets are state puppets.",
        "role": "Conspiracy media distrust trope.",
    },
    "verheimlichen": {
        "transliteration": "verheimlichen",
        "language": "German",
        "translation": "Keep secret / Conceal deliberately",
        "meaning": "Accusing authorities of hiding crucial facts from citizens.",
        "role": "Cover-up conspiracy trigger.",
    },
    "zitronensaft": {
        "transliteration": "zitronensaft",
        "language": "German",
        "translation": "Lemon juice",
        "meaning": "Citrus juice.",
        "role": "Dietary ingredient in alternative remedy claims.",
    },
    "backpulver": {
        "transliteration": "backpulver",
        "language": "German",
        "translation": "Baking powder / Sodium bicarbonate",
        "meaning": "Leavening agent used in baking.",
        "role": "Subject of persistent pseudoscientific cancer cure myths.",
    },
    "wundermittel": {
        "transliteration": "wundermittel",
        "language": "German",
        "translation": "Miracle cure / Panacea",
        "meaning": "Supposed remedy that cures severe illnesses effortlessly.",
        "role": "Pseudoscience indicator promising unverified magic results.",
    },
    "krebs": {
        "transliteration": "krebs",
        "language": "German",
        "translation": "Cancer",
        "meaning": "Oncological disease.",
        "role": "High-risk disease noun.",
    },
    "sofort": {
        "transliteration": "sofort",
        "language": "German",
        "translation": "Immediately / Right now",
        "meaning": "Urgent temporal adverb.",
        "role": "Urgency trigger driving unverified reshares.",
    },
    "teilen": {
        "transliteration": "teilen",
        "language": "German",
        "translation": "Share / Distribute",
        "meaning": "Forwarding or reposting on social networks.",
        "role": "Social media call to action.",
    },
    "gelöscht": {
        "transliteration": "geloescht",
        "language": "German",
        "translation": "Deleted / Removed / Censored",
        "meaning": "Taken down from platforms.",
        "role": "Censorship paranoia trigger ('share before it's deleted').",
    },
    "schlafschafe": {
        "transliteration": "schlafschafe",
        "language": "German",
        "translation": "Sleep-sheep / Sheeple",
        "meaning": "Querdenker insult targeting citizens who trust scientific and medical facts.",
        "role": "Conspiracy in-group slang.",
    },
    "volksverräter": {
        "transliteration": "volksverraeter",
        "language": "German",
        "translation": "Traitors of the people",
        "meaning": "Aggressive political slur used against democratic representatives.",
        "role": "Extremist rhetorical trigger.",
    },
    "klimalüge": {
        "transliteration": "klimaluege",
        "language": "German",
        "translation": "Climate lie",
        "meaning": "Denialist term claiming human-induced climate change is fabricated.",
        "role": "Climate misinformation marker.",
    },
    "robert": {
        "transliteration": "robert",
        "language": "German",
        "translation": "Robert (in Robert Koch Institute)",
        "meaning": "First name of famed German bacteriologist.",
        "role": "Part of Germany's official health institute name.",
    },
    "koch-institut": {
        "transliteration": "koch-institut",
        "language": "German",
        "translation": "Koch Institute (RKI)",
        "meaning": "Germany's federal epidemiological and public health institute.",
        "role": "Highest-tier institutional credibility reference.",
    },
    "rki": {
        "transliteration": "RKI",
        "language": "German",
        "translation": "Robert Koch Institute",
        "meaning": "Official acronym for Germany's federal disease prevention agency.",
        "role": "Verified public health reference.",
    },
    "onkologen": {
        "transliteration": "onkologen",
        "language": "German",
        "translation": "Oncologists / Cancer specialists",
        "meaning": "Medical specialists who treat tumors and cancer.",
        "role": "Credentialed medical consensus reference.",
    },
    "wissenschaftlichen": {
        "transliteration": "wissenschaftlichen",
        "language": "German",
        "translation": "Scientific / Academic",
        "meaning": "Conforming to empirical scientific method.",
        "role": "Methodological credibility adjective.",
    },
    "nachweis": {
        "transliteration": "nachweis",
        "language": "German",
        "translation": "Proof / Evidence / Clinical demonstration",
        "meaning": "Empirical verification or substantiation.",
        "role": "Scientific evidence noun.",
    },
    "faktencheck": {
        "transliteration": "faktencheck",
        "language": "German",
        "translation": "Fact Check",
        "meaning": "Systematic verification of claims against verified facts.",
        "role": "Fact-checking discourse marker.",
    },
    "widerlegt": {
        "transliteration": "widerlegt",
        "language": "German",
        "translation": "Refuted / Debunked / Disproven",
        "meaning": "Demonstrated with facts to be false.",
        "role": "Debunking confirmation verb.",
    },

    # ==================== ENGLISH TOKENS ====================
    "shocking": {
        "transliteration": "shocking",
        "language": "English",
        "translation": "Shocking / Startling",
        "meaning": "Causing intense surprise or emotional distress.",
        "role": "Sensational clickbait adjective.",
    },
    "revelation": {
        "transliteration": "revelation",
        "language": "English",
        "translation": "Revelation / Disclosure",
        "meaning": "Dramatically disclosed fact.",
        "role": "Expose headline trope.",
    },
    "miracle": {
        "transliteration": "miracle",
        "language": "English",
        "translation": "Miracle / Wonder",
        "meaning": "Extraordinary event transcending nature.",
        "role": "Pseudoscience red flag adjective.",
    },
    "cure": {
        "transliteration": "cure",
        "language": "English",
        "translation": "Cure / Healing",
        "meaning": "Complete eradication of a disease.",
        "role": "Health claim noun.",
    },
    "peer-reviewed": {
        "transliteration": "peer-reviewed",
        "language": "English",
        "translation": "Peer-Reviewed",
        "meaning": "Critically evaluated by independent domain scientists prior to publication.",
        "role": "Gold-standard scientific credibility indicator.",
    },
    "study": {
        "transliteration": "study",
        "language": "English",
        "translation": "Study / Investigation",
        "meaning": "Systematic research paper or clinical trial.",
        "role": "Academic research noun.",
    },
    "lancet": {
        "transliteration": "lancet",
        "language": "English",
        "translation": "The Lancet",
        "meaning": "World-leading, high-impact medical research journal.",
        "role": "Authoritative scientific publisher citation.",
    },
    "confirmed": {
        "transliteration": "confirmed",
        "language": "English",
        "translation": "Confirmed / Verified",
        "meaning": "Validated by authoritative evidence.",
        "role": "Fact-checking verification verb.",
    },
    "oncologists": {
        "transliteration": "oncologists",
        "language": "English",
        "translation": "Oncologists / Cancer Doctors",
        "meaning": "Medical physicians specializing in cancer diagnosis and treatment.",
        "role": "Credentialed medical expert reference.",
    },
}


def lookup_token_meaning(token: str, language: Optional[str] = None) -> Dict[str, Any]:
    """Look up English translation, transliteration, and contextual role for any token."""
    cleaned = token.strip().lower().replace(":", "").replace("!", "").replace(",", "").replace(".", "").replace('"', "")
    
    # 1. Exact match in glossary
    if cleaned in MULTILINGUAL_GLOSSARY:
        data = dict(MULTILINGUAL_GLOSSARY[cleaned])
        data["original_token"] = token
        return data

    # 2. Case-insensitive or stripped match
    for k, v in MULTILINGUAL_GLOSSARY.items():
        if k.lower() == cleaned:
            data = dict(v)
            data["original_token"] = token
            return data

    # 3. Detect script & construct intelligent fallback
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", token))
    has_telugu = bool(re.search(r"[\u0C00-\u0C7F]", token))
    has_latin = bool(re.search(r"[a-zA-ZäöüßÄÖÜẞ]", token))

    if has_devanagari:
        lang_detected = "Hindi (Devanagari)"
        src_code = "hi"
    elif has_telugu:
        lang_detected = "Telugu (తెలుగు)"
        src_code = "te"
    elif has_latin:
        src_code = "de" if language == "de" or any(c in token.lower() for c in "äöüß") else "en"
        lang_detected = "German" if src_code == "de" else "English / Latin Script"
    else:
        lang_detected = "Punctuation / Symbol"
        src_code = "auto"

    # 4. Dynamic translation for unknown tokens
    translated_meaning = token
    if src_code != "en" and re.search(r"\w", token):
        try:
            from src.translation.translator import GLOBAL_TRANSLATOR
            trans_res = GLOBAL_TRANSLATOR.translate(token, source_lang=src_code, target_lang="en")
            if trans_res.get("translated_text") and trans_res["translated_text"].strip():
                translated_meaning = trans_res["translated_text"].strip()
        except Exception:
            pass

    return {
        "original_token": token,
        "transliteration": token,
        "language": lang_detected,
        "translation": translated_meaning,
        "meaning": f"Contextual lexical element in {lang_detected} (English: '{translated_meaning}').",
        "role": "Contributing discourse token evaluated by the multilingual classifier.",
    }

