"""Curated multilingual native slang, colloquialisms, and rhetorical markers.

Covers English (en), Hindi (hi), Telugu (te), and German (de), including
code-mixed transliterations (Hinglish, Tenglish), WhatsApp forward triggers,
sensationalism vocabulary, and verified fact-checking / institutional indicators.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Set

SLANG_LEXICONS: Dict[str, Dict[str, Dict[str, str]]] = {
    "hi": {
        "misinformation_triggers": {
            "अफवाह": "Rumor or unverified gossip circulating widely.",
            "दुष्प्रचार": "Malicious propaganda or deliberate disinformation.",
            "फर्जी": "Fake, fraudulent, or illegitimate claim.",
            "साजिश": "Conspiracy plot or illicit secret scheme.",
            "षड्यंत्र": "Deep conspiracy or covert political scheming.",
            "झूठी खबर": "False news story or fabricated report.",
            "घोटाला": "Scam, scandal, or fraudulent operation.",
            "गोदी मीडिया": "Polemical slang alleging mainstream media bias/propaganda.",
            "अंधभक्त": "Derogatory political slang denoting blind partisan followers.",
            "चमचा": "Slang denoting sycophantic partisan loyalty.",
            "pakka sach": "Transliterated slang asserting undeniable truth without evidence.",
            "farzi": "Transliterated slang for fake or counterfeit.",
            "godi media": "Transliterated polemical media bias slang.",
            "andhabhakt": "Transliterated partisan blind follower slang.",
            "dushprachar": "Transliterated term for malicious propaganda.",
        },
        "sensationalism_slang": {
            "सनसनीखेज": "Sensationalist, inflammatory headline rhetoric.",
            "भंडाफोड़": "Colloquial term for a massive expose or bust.",
            "वायरल सच": "Clickbait phrase claiming to reveal the real viral truth.",
            "पक्का सबूत": "Colloquial assertion of absolute proof.",
            "चौंकाने वाला": "Shocking or staggering revelation trope.",
            "खुफिया रिपोर्ट": "Claim of an exclusive secret intelligence report.",
            "गुप्त खुलासा": "Secret revelation intentionally kept hidden.",
            "खूनी खेल": "Sensational rhetoric describing alleged violent machinations.",
            "हड़कंप": "Sensational panic or widespread commotion term.",
            "कड़वा सच": "Sensational assertion of uncomfortable suppressed truth.",
            "खतरे में": "Fear-mongering trigger suggesting imminent existential danger.",
            "bhandaphod": "Transliterated colloquial expose/bust marker.",
            "chaukaane wala": "Transliterated shocking revelation marker.",
            "viral sach": "Transliterated clickbait viral truth marker.",
        },
        "urgency_forwarding_cues": {
            "तुरंत शेयर करें": "WhatsApp urgency trigger demanding instant sharing.",
            "सबको फॉरवर्ड करें": "Urgent forward call to action before checking facts.",
            "डिलीट होने से पहले देखें": "Urgency cue claiming imminent platform censorship.",
            "सावधान रहें": "Alarmist advisory urging recipient to broadcast widely.",
            "कसम से": "Emotional oath-swearing used to bypass skepticism.",
            "100% गारंटी": "Spurious certainty claim used in hoaxes and scams.",
            "turant share karo": "Transliterated immediate sharing pressure cue.",
            "sabko bhejo": "Transliterated forward-to-all pressure cue.",
            "delete hone se pehle": "Transliterated censorship fear trigger.",
        },
        "miracle_pseudoscience": {
            "चमत्कारी इलाज": "Pseudoscience claim of a miraculous disease cure.",
            "गुप्त नुस्खा": "Alternative medicine claim of a hidden miraculous recipe.",
            "फ्री रिचार्ज": "Phishing and financial scam lure offering free telecom credit.",
            "मुफ्त योजना": "Fraudulent scheme claiming government cash giveaways.",
            "कैंसर का पक्का इलाज": "Unsubstantiated medical cure claim.",
            "घर बैठे पैसे": "Financial get-rich-quick fraud lure.",
            "chamatkari ilaj": "Transliterated miracle cure claim.",
            "gupt nuskha": "Transliterated secret recipe claim.",
            "muft recharge": "Transliterated free recharge scam phrase.",
        },
        "reliable_verification_markers": {
            "आधिकारिक बयान": "Official authorized press release or government statement.",
            "प्रेस सूचना ब्यूरो": "Press Information Bureau (PIB), India's official agency.",
            "पीआईबी": "PIB official fact-check designation.",
            "तथ्य जांच": "Formal fact-checking clarification.",
            "पुष्टि की गई": "Factually verified and corroborated by authentic sources.",
            "अध्ययन के अनुसार": "Referencing peer-reviewed scientific or academic research.",
            "स्वास्थ्य मंत्रालय": "Ministry of Health and Family Welfare official notice.",
            "आईसीएमआर": "Indian Council of Medical Research verified guideline.",
            "वैज्ञानिकों ने स्पष्ट किया": "Clarification issued by credentialed scientists.",
            "विश्व स्वास्थ्य संगठन": "World Health Organization (WHO) verified release.",
            "भारतीय रिजर्व बैंक": "Reserve Bank of India (RBI) official regulatory advisory.",
            "मौसम विभाग": "India Meteorological Department (IMD) verified report.",
            "साक्ष्य आधारित": "Evidence-based empirical findings.",
        },
    },
    "te": {
        "misinformation_triggers": {
            "వదంతులు": "Telugu vernacular term for unverified rumors and hoaxes.",
            "దుష్ప్రచారం": "Deliberate disinformation campaign or malicious propaganda.",
            "కుట్ర": "Conspiracy plot or covert sinister narrative.",
            "నకిలీ": "Fake, counterfeit, or forged claim.",
            "పుకార్లు": "Colloquial term for widespread baseless rumors.",
            "దొంగ వార్తలు": "Colloquial vernacular for fake news stories.",
            "మాయ మాటలు": "Deceptive or manipulative statements.",
            "మోసం": "Fraud, scam, or intentional deceit.",
            "vaddanthulu": "Transliterated Telugu term for viral rumors.",
            "dushpracharam": "Transliterated term for malicious propaganda.",
            "nakili": "Transliterated term for fake or fake news.",
            "pukarlu": "Transliterated colloquial rumors.",
            "kutra": "Transliterated conspiracy term.",
        },
        "sensationalism_slang": {
            "సంచలనం": "Sensational or explosive news label.",
            "బట్టబయలు": "Colloquial term for exposing hidden secrets or busting hoaxes.",
            "గుట్టు రట్టు": "Popular idiom for catching someone red-handed or busting secrets.",
            "షాకింగ్ న్యూస్": "Sensational clickbait shock label.",
            "బ్రేకింగ్ న్యూస్": "Overused sensational breaking news banner.",
            "అసలు నిజం": "Sensational promise of unveiling the real suppressed truth.",
            "భయంకర నిజం": "Alarmist assertion of a terrifying hidden reality.",
            "ప్రభుత్వం దాచిపెట్టిన రహస్యం": "Conspiratorial claim of state-level secrecy.",
            "వెలుగులోకి వచ్చిన నిజం": "Sensationalist reveal rhetoric.",
            "పక్కా ప్రూఫ్": "Colloquial assertion of undeniable proof.",
            "sanchalanam": "Transliterated sensation marker.",
            "battabayalu": "Transliterated Telugu expose slang.",
            "guttu rattu": "Transliterated secret exposed idiom.",
            "asalu nijam": "Transliterated real truth promise.",
        },
        "urgency_forwarding_cues": {
            "తక్షణమే అందరికీ పంపండి": "WhatsApp viral demand urging immediate broadcast.",
            "వెంటనే షేర్ చేయండి": "Urgent sharing command to maximize reach.",
            "డిలీట్ చేసేలోపే చూడండి": "Scarcity trigger claiming video will be deleted.",
            "తీవ్ర హెచ్చరిక": "Alarmist warning designed to induce panicked forwarding.",
            "నమ్మలేని నిజం": "Sensational disbelief trigger.",
            "ventane share cheyandi": "Transliterated urgent sharing command.",
            "andariki pampandi": "Transliterated forward-to-all trigger.",
        },
        "miracle_pseudoscience": {
            "రహస్య మందు": "Miracle drug or secret cure claim.",
            "అద్భుత ఔషధం": "Pseudoscience claim of a magical remedy.",
            "ఉచిత రీఛార్జ్": "Phishing telecom scam offering free mobile top-ups.",
            "ఉచిత పథకం": "Fraudulent government monetary grant lure.",
            "adbhuta mandu": "Transliterated miracle remedy slang.",
            "uchitha recharge": "Transliterated free recharge scam.",
        },
        "reliable_verification_markers": {
            "అధికారిక ప్రకటన": "Official announcement from authorized governance body.",
            "వైద్యుల పరిశోధన": "Verified medical and clinical research findings.",
            "నిపుణుల వెల్లడి": "Clarification provided by recognized domain experts.",
            "ఫ్యాక్ట్ చెక్": "Formal fact-checking analysis and verification.",
            "ఆరోగ్య శాఖ వెల్లడి": "Official release from State/Central Health Department.",
            "నివేదిక ప్రకారం": "Credible reference to an authenticated report.",
            "శాస్త్రవేత్తల బృందం": "Statement verified by scientific research panel.",
            "పోలీసుల హెచ్చరిక": "Police advisory debunking fraudulent viral rumors.",
            "నిరూపించబడలేదు": "Empirical clarification that a viral claim is unproven.",
        },
    },
    "de": {
        "misinformation_triggers": {
            "Lügenpresse": "Historically loaded pejorative attacking mainstream journalism.",
            "Systemmedien": "Conspiratorial term alleging state-controlled media apparatus.",
            "Mainstream-Medien": "Derogatory term used to discredit established journalism.",
            "Verschwörung": "Conspiracy theory asserting sinister elite control.",
            "Schlafschafe": "Querdenker slang mocking citizens who accept factual consensus.",
            "Volksverräter": "Extremist rhetorical slur accusing leaders of treason.",
            "Corona-Diktatur": "Querdenker polemic framing public health rules as totalitarianism.",
            "Staatsfunk": "Pejorative label for public service broadcasting.",
            "Gleichgeschaltet": "Historical totalitarian term reused to claim uniform media bias.",
            "Zensiert": "Victimhood rhetoric claiming factual moderation is censorship.",
            "Klimalüge": "Climate change denial slang asserting global warming is fabricated.",
            "Gerüchteküche": "Vernacular term for a breeding ground of baseless rumors.",
        },
        "sensationalism_slang": {
            "Aufgedeckt": "Sensationalist reveal trigger promising hidden revelations.",
            "Geheimplan": "Conspiratorial narrative asserting covert globalist agendas.",
            "Hinter den Kulissen": "Sensational claim of behind-the-curtain machinations.",
            "Verheimlicht": "Claim that critical facts are being deliberately hidden.",
            "Totgeschwiegen": "Sensational accusation that media is suppressing a story.",
            "Skandal": "Inflammatory framing of ordinary events as massive corruption.",
            "Panikmache": "Rhetorical charge that verified scientific warnings are fear-mongering.",
            "Massenverblödung": "Derogatory rhetoric describing public information acceptance.",
            "Das wollen SIE verschweigen": "Conspiratorial trope about sinister elite secrecy.",
        },
        "urgency_forwarding_cues": {
            "Sofort teilen": "Urgent call to action on Telegram/WhatsApp before verification.",
            "Bevor es gelöscht wird": "Urgency trigger claiming content is about to be censored.",
            "Unbedingt ansehen": "Clickbait demand to watch immediately.",
            "Aufwachen": "Call to awaken from alleged mainstream media deception.",
            "Weiterleiten": "Direct forward prompt across private messaging channels.",
        },
        "miracle_pseudoscience": {
            "Wundermittel": "Pseudoscience claim of a miraculous, unverified cure.",
            "Zwangsimpfung": "Inflammatory anti-vaccine conspiracy trope.",
            "Pharmalobby": "Conspiracy narrative attributing medicine to malicious profit plots.",
            "Great Reset": "Conspiracy myth alleging a global economic enslavement scheme.",
            "Chemtrails": "Pseudoscience conspiracy regarding airplane condensation trails.",
        },
        "reliable_verification_markers": {
            "Laut Robert Koch-Institut": "Official data and guidance from Germany's RKI institute.",
            "RKI": "Robert Koch Institute epidemiological reference.",
            "Offizielle Stellungnahme": "Verified official statement from government/regulator.",
            "Studie bestätigt": "Peer-reviewed scientific study confirmation.",
            "Faktencheck": "Formal journalistic fact-checking verification.",
            "Wissenschaftlicher Dienst": "Official Parliamentary Scientific Research Service.",
            "Bundesministerium für Gesundheit": "Federal Ministry of Health official advisory.",
            "Widerlegt": "Fact-checking clarification that a claim is demonstrably false.",
            "Peer-Review": "Scholarly peer-reviewed validation standard.",
            "Tagesschau": "Established verified public news reporting.",
            "DPA Faktencheck": "German Press Agency (DPA) verified fact-check.",
            "Evidenzbasiert": "Grounded in verifiable, empirical scientific evidence.",
        },
    },
    "en": {
        "misinformation_triggers": {
            "fake news": "Sensational or weaponized term for fabricated information.",
            "deep state": "Conspiracy trope alleging a secret government cabal.",
            "cover-up": "Assertion that government or corporations are suppressing facts.",
            "rigged": "Unsubstantiated allegation that voting/systems are manipulated.",
            "propaganda": "Accusation that factual news is state/corporate manipulation.",
            "sheeple": "Pejorative slang for people trusting scientific or news consensus.",
            "psyop": "Conspiracy term claiming public events are psychological operations.",
            "hoax": "Fabricated falsehood designed to deceive or defraud.",
            "mainstream media won't tell you": "Classic conspiratorial trope isolating readers.",
        },
        "sensationalism_slang": {
            "shocking revelation": "Sensational clickbait banner.",
            "exposed": "Dramatic expose framing for unverified claims.",
            "secret leaked document": "Unauthenticated sensational disclosure claim.",
            "bombshell": "Overused sensational headline marker.",
            "smoking gun": "Hyperbolic claim of undeniable incriminating evidence.",
            "they are hiding this": "Conspiratorial elite-secrecy framing.",
            "doctors are baffled": "Sensational medical clickbait trope.",
            "what they don't want you to know": "Clickbait curiosity gap formula.",
        },
        "urgency_forwarding_cues": {
            "share before deleted": "Censorship fear trigger driving viral forwards.",
            "forward to everyone": "Direct viral forwarding demand.",
            "don't ignore this": "Urgency trigger exploiting personal anxiety.",
            "urgent warning": "Alarmist headline prompting rapid reshares.",
            "wake up": "Conspiratorial call-to-action.",
            "send to 10 friends": "Classic chain-letter phishing mechanism.",
        },
        "miracle_pseudoscience": {
            "miracle cure": "Pseudoscience claim of effortless disease eradication.",
            "big pharma doesn't want you to know": "Medical conspiracy trope.",
            "100% natural cure": "Unsubstantiated herbal/holistic health guarantee.",
            "free gift card click here": "Phishing and identity-theft lure.",
            "secret mineral cures": "Alternative medicine hoax vocabulary.",
            "guaranteed overnight results": "Commercial and wellness fraud trope.",
        },
        "reliable_verification_markers": {
            "peer-reviewed study": "Validated academic research under peer evaluation.",
            "world health organization": "WHO international health authority release.",
            "cdc confirmed": "Centers for Disease Control official public notice.",
            "fda approved": "Food and Drug Administration certified standard.",
            "reuters fact check": "Independent wire service verification.",
            "ap news reports": "Associated Press accredited journalistic reporting.",
            "scientific consensus": "Overwhelming consensus among qualified domain experts.",
            "controlled clinical trial": "Rigorous medical study methodology.",
            "official statement": "Authorized institutional release.",
            "debunked by experts": "Empirical refutation of an inaccurate viral claim.",
        },
    },
}


def get_all_slang_words(language: str | None = None) -> List[str]:
    """Retrieve all curated slang and marker phrases for a specific language or all languages."""
    words: Set[str] = set()
    target_langs = [language] if language and language in SLANG_LEXICONS else list(SLANG_LEXICONS.keys())
    for lang in target_langs:
        for category, terms in SLANG_LEXICONS[lang].items():
            words.update(terms.keys())
    return sorted(words, key=len, reverse=True)


def match_slang_in_text(text: str, language: str | None = None) -> List[Dict[str, Any]]:
    """Identify all native slang, colloquial, and rhetorical markers present in text.

    Returns structured entries containing the matched term, language, category,
    gloss definition, and character offset spans.
    """
    if not text or not text.strip():
        return []

    target_langs = [language] if language and language in SLANG_LEXICONS else list(SLANG_LEXICONS.keys())
    matches: List[Dict[str, Any]] = []
    seen_spans: Set[tuple[int, int]] = set()

    for lang in target_langs:
        for category, terms in SLANG_LEXICONS[lang].items():
            for term, gloss in terms.items():
                pattern = re.compile(re.escape(term), re.IGNORECASE)
                for match in pattern.finditer(text):
                    span = match.span()
                    # Prevent duplicate or completely contained span overlaps
                    if span not in seen_spans:
                        seen_spans.add(span)
                        matches.append({
                            "term": match.group(0),
                            "matched_lexicon_term": term,
                            "language": lang,
                            "category": category,
                            "gloss": gloss,
                            "start": span[0],
                            "end": span[1],
                            "polarity": "reliable" if category == "reliable_verification_markers" else "misinformation",
                        })

    return sorted(matches, key=lambda x: (x["start"], -len(x["term"])))
