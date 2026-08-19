# Explainable Multilingual Misinformation Detection

Research and production framework for measuring multilingual misinformation detection and explanation reliability across **English (en), Hindi (hi), Telugu (te), and German (de)** with a specialized focus on **native slang, colloquial WhatsApp/social-media triggers, sensationalism cues, and token-level attribution explainability**.

---

## 🌟 Key Features

1. **Multilingual Native Slang & Rhetorical Lexicons (`src/features/slang_lexicons.py`)**:
   - **Hindi (`hi`) / Hinglish:** Vernacular rumor markers (*afwah*, *farzi*, *dushprachar*), sensationalism (*bhandaphod*, *sansanikhez*, *viral sach*), political polarization (*godi media*, *andhabhakt*, *chamcha*), urgent forward triggers (*turant share karein*, *sabko bhejo*), and miracle cure hoaxes (*chamatkari ilaj*, *gupt nuskha*).
   - **Telugu (`te`) / Tenglish:** Colloquial rumor markers (*vaddanthulu*, *dushpracharam*, *pukarlu*, *nakili*), expose slang (*sanchalanam*, *battabayalu*, *guttu rattu*, *asalu nijam*), miracle drug claims (*adbhuta aushadham*, *rahasya mandu*), and urgency triggers (*ventane share cheyandi*, *andariki pampandi*).
   - **German (`de`):** Querdenker & Telegram fake news vocabulary (*Lügenpresse*, *Systemmedien*, *Schlafschafe*, *Volksverräter*, *Corona-Diktatur*, *Klimalüge*, *Aufgedeckt*, *Wundermittel*, *Sofort teilen bevor es gelöscht wird*).
   - **English (`en`):** Sensational clickbait & conspiracy tropes (*miracle cure*, *big pharma coverup*, *deep state*, *share before deleted*, *secret leaked memo*).
   - **Verification Markers:** Official fact-checking & institutional authorities across all 4 languages (PIB, ICMR, WHO, CDC, RKI, DPA Faktencheck, Factly Telugu, Lancet).

2. **Indic & Multilingual Script Normalization (`src/data/normalizer.py`)**:
   - Zero-Width Joiner (`\u200D`) and Non-Joiner (`\u200C`) cleaning for Devanagari and Telugu.
   - Unicode NFC normalization and German umlaut/ligature preservation.
   - Punctuation emotional arousal indicators (`!!!`, `???`).

3. **Hybrid Slang & Subword Feature Engineering (`src/features/feature_extractor.py`)**:
   - Subword character N-grams (3-5 grams) to handle morphologically rich languages (Telugu, German) and spelling variations in transliterations.
   - Word N-grams (1-3 grams) for phrase detection.
   - Dense native slang category frequencies, polarity, and density scores.

4. **Explainability Engine & Faithfulness (`src/explainability/`)**:
   - Token-level perturbation feature attribution (positive = pushes toward misinformation, negative = pushes toward reliable).
   - Interactive Color-Coded Attribution Heatmaps.
   - Native Slang & Trigger Inspector with English translations/glosses.
   - Faithfulness evaluation via **Deletion Drop** (Comprehensiveness) and **Sufficiency Retention**.

5. **Interactive Web Dashboard & REST API (`src/app.py`)**:
   - FastAPI server with glassmorphism UI.
   - Real-time prediction gauge, risk meter, attribution heatmap, and native slang badges.
   - Preloaded sample claims in Hindi, Telugu, German, and English.

---

## 🚀 1-Click Quick Start

You can start the entire system and launch the interactive web dashboard with a single command:

```powershell
python start.py
```

*(Or simply double-click [`start.bat`](file:///c:/Users/Dharmik/Desktop/Explainable%20Multilingual%20Misinformation%20Detection/start.bat) on Windows)*

`start.py` automatically:
1. Verifies dataset preparation and creates disjoint splits if needed.
2. Trains and saves the multilingual hybrid models if needed.
3. Launches the web server at `http://127.0.0.1:8000` and automatically opens your default browser.

---

## 🛠️ Step-by-Step CLI Commands

Open `http://127.0.0.1:8000` in your browser to interact with the system.

---

## 📊 Dataset Schema

Required columns: `claim_id,text,language,label,source,claim_family,evidence_url`.
- `language`: `en`, `hi`, `te`, `de`
- `label`: `reliable` or `misinformation`
- `claim_family`: Strictly disjoint family grouping preventing train/test data leakage.

---

## 📁 Project Layout

```
├── configs/
│   └── baseline.json               # Training & vectorizer hyperparameter configs
├── data/
│   ├── raw/claims.csv              # Evidence-backed multilingual claims with native slang
│   └── processed/                  # Cleaned & family-disjoint splits (train/val/test)
├── models/                         # Serialized model artifacts (.joblib)
├── results/
│   └── tables/                     # Evaluation metrics (overall & per-language)
├── src/
│   ├── app.py                      # FastAPI web app & REST API
│   ├── data/
│   │   ├── normalizer.py           # Indic/Multilingual Unicode & ZWJ normalizer
│   │   ├── prepare.py              # Schema validation & dataset cleaner
│   │   └── splitter.py             # Family-disjoint dataset splitter
│   ├── explainability/
│   │   ├── explainer.py            # Token attribution & heatmap generator
│   │   └── faithfulness.py         # Deletion drop & sufficiency metrics
│   ├── features/
│   │   ├── feature_extractor.py    # Hybrid subword TF-IDF + slang extractor
│   │   └── slang_lexicons.py       # Curated EN/HI/TE/DE native slang dictionaries
│   └── training/
│       └── train_baselines.py      # Baseline and hybrid model training pipeline
├── tests/
│   └── test_system.py              # Automated unit & integration tests
├── implementationplan.txt          # Implementation plan in plain notepad text
└── requirements.txt                # Dependencies
```
