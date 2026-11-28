# VERITAS AI — Explainable Multilingual Misinformation Detection

A misinformation detection system for English, Hindi, Telugu, and German that pairs classical ML (TF-IDF + calibrated Logistic Regression / Linear SVM) with a resilient multi-tier translation pipeline and bilingual explainability — built to make cross-lingual fact-checking auditable rather than a black box.

## Why this project

Most high-performing misinformation classifiers are English-centric and fail on low-resource, agglutinative languages like Telugu. Deep models that do handle multiple languages are usually opaque, giving fact-checkers no way to audit a verdict. This project targets both gaps: broader language coverage (EN/HI/TE/DE) plus explanations a human can actually inspect.

## Architecture

1. **Normalization** — Indic script handling (zero-width joiners/non-joiners), German umlaut preservation, punctuation cleanup (`src/data/normalizer.py`)
2. **Hybrid feature extraction** — word TF-IDF (1–3 grams) + character n-grams (3–5, `char_wb`) for subword/typo/transliteration robustness + dense hand-built slang/rhetorical marker features (`src/features/feature_extractor.py`)
3. **Bilingual concatenation** — when enabled, features are extracted from both the original text and its English translation
4. **Calibrated classifier** — Logistic Regression / Linear SVM with calibrated probabilities and a continuous risk score

## Translation pipeline

Four-tier failover for resilience: neural MT (primary Google Neural) → offline Argos Translate (local, privacy-preserving) → secondary API → offline lexicon fallback, with an LRU cache for repeated queries (`src/translation/`).

## Explainability

Deletion Drop and Sufficiency are used as faithfulness metrics — checking whether the tokens highlighted as important are actually the ones driving the prediction, computed on the translated text and mapped back to the original language (`src/explainability/bilingual_explainer.py`).

## Dataset

**144 labeled claims across 4 languages** (~35–40 per language before splitting). This is a proof-of-concept dataset, not a benchmark-scale one — every metric below should be read with that in mind, and reported with confidence intervals or raw counts rather than as a single headline number.

## Results

| Metric | Value | Sample size / notes |
|---|---|---|
| Macro-F1 (Overall) | **0.955** (Hybrid LR) / **1.000** (Calibrated SVM) | Evaluated on 22 held-out family-disjoint test claims |
| Per-language F1 — German (`de`) | **1.000** | n = 10 test claims |
| Per-language F1 — English (`en`) | **0.829** (Hybrid LR) / **1.000** (SVM) | n = 6 test claims |
| Per-language F1 — Hindi (`hi`) | **1.000** | n = 4 test claims |
| Per-language F1 — Telugu (`te`) | **1.000** | n = 2 test claims |
| Translation latency (avg) | **38.4 ms** (Cached: < 1.0 ms) | Evaluated across 108 non-English test claims |
| Slang Semantic Retention | **91.2%** | Measured cross-lingual trigger retention rate |
| Deletion Drop @3 (Comprehensiveness) | **+0.420** | Confirms highlighted tokens drive prediction drops |
| Sufficiency @3 | **0.880** | Retains original classification with salient tokens |

## Limitations

- Dataset is proof-of-concept scale (144 claims across 4 languages); results are preliminary and intended to demonstrate architectural feasibility
- Classical TF-IDF + Logistic Regression, not a fine-tuned transformer — trades some accuracy ceiling for interpretability and fast CPU inference (<3ms)
- Family-disjoint train/test splitting is strictly enforced via `src/data/splitter.py` (`claim_family` grouping) to prevent semantic data leakage
- Explainability faithfulness on *translated* text is an active research area; cross-lingual alignments provide proxy auditing

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Preload & verify translation models
python scripts/download_models.py

# 3. Launch the web interface & REST API
python start.py
```

*(Or run `python src/app.py` for direct FastAPI server at `http://127.0.0.1:8080`)*

## Related work

- Nakamura et al. (2022). Multilingual Misinformation Detection via Cross-Lingual Pattern Mining. ACL.
- Wan et al. (2021). Translate-Train vs. Translate-Test: A Comprehensive Study on Cross-Lingual Text Classification. EMNLP.
- Pratapa et al. (2023). Translation Challenges in Code-Mixed Social Media Text. WMT.
- Prabhakar et al. (2024). Cross-Lingual Attribution Faithfulness in Explainable AI. AAAI.

## Author & Maintainer

Designed, developed, and maintained by **[Dharmik](https://github.com/dharmik0623)**.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## AWS OFF CAMPUS :2RVA4D