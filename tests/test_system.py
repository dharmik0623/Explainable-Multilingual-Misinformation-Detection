"""Comprehensive unit and integration test suite for multilingual misinformation detection."""
from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src.app import app
from src.data.normalizer import normalize_text, tokenize_multilingual
from src.data.prepare import prepare
from src.data.splitter import split
from src.explainability.explainer import MultilingualMisinformationExplainer
from src.explainability.faithfulness import deletion_drop, evaluate_faithfulness
from src.features.feature_extractor import SlangLinguisticFeatureExtractor, create_hybrid_feature_union
from src.features.slang_lexicons import get_all_slang_words, match_slang_in_text


class TestMultilingualNormalization(unittest.TestCase):
    def test_indic_zwj_removal(self):
        # Text with zero-width joiner \u200d and non-joiner \u200c
        text = "న\u200dకిలీ వా\u200cర్త"
        normalized = normalize_text(text, preserve_case=True)
        self.assertNotIn("\u200d", normalized)
        self.assertNotIn("\u200c", normalized)

    def test_german_umlauts(self):
        text = "Lügenpresse & Verschwörung"
        normalized = normalize_text(text, preserve_case=True)
        self.assertIn("ü", normalized)
        self.assertIn("ö", normalized)

    def test_tokenization_indic(self):
        hi_text = "सनसनीखेज भंडाफोड़: तुरंत शेयर करें!"
        tokens = tokenize_multilingual(hi_text)
        self.assertIn("सनसनीखेज", tokens)
        self.assertIn("भंडाफोड़", tokens)

        te_text = "సంచలనం బట్టబయలు: ఫ్యాక్ట్ చెక్!"
        tokens_te = tokenize_multilingual(te_text)
        self.assertIn("సంచలనం", tokens_te)
        self.assertIn("బట్టబయలు", tokens_te)


class TestSlangLexicons(unittest.TestCase):
    def test_slang_retrieval(self):
        all_words = get_all_slang_words()
        self.assertGreater(len(all_words), 40)

    def test_hindi_slang_matching(self):
        text = "सनसनीखेज भंडाफोड़: हल्दी से कैंसर का चमत्कारी इलाज, तुरंत शेयर करें!"
        matches = match_slang_in_text(text, language="hi")
        matched_terms = [m["matched_lexicon_term"] for m in matches]
        self.assertIn("सनसनीखेज", matched_terms)
        self.assertIn("भंडाफोड़", matched_terms)
        self.assertIn("चमत्कारी इलाज", matched_terms)

    def test_telugu_slang_matching(self):
        text = "సంచలనం బట్టబయలు: వేడి నీళ్లలో నిమ్మరసం అద్భుత ఔషధం!"
        matches = match_slang_in_text(text, language="te")
        matched_terms = [m["matched_lexicon_term"] for m in matches]
        self.assertIn("సంచలనం", matched_terms)
        self.assertIn("బట్టబయలు", matched_terms)
        self.assertIn("అద్భుత ఔషధం", matched_terms)

    def test_german_slang_matching(self):
        text = "Die Lügenpresse und Systemmedien verheimlichen das Wundermittel!"
        matches = match_slang_in_text(text, language="de")
        matched_terms = [m["matched_lexicon_term"] for m in matches]
        self.assertIn("Lügenpresse", matched_terms)
        self.assertIn("Systemmedien", matched_terms)
        self.assertIn("Wundermittel", matched_terms)

    def test_english_slang_matching(self):
        text = "SHOCKING REVELATION: miracle cure hidden by big pharma! Share before deleted!"
        matches = match_slang_in_text(text, language="en")
        matched_terms = [m["matched_lexicon_term"] for m in matches]
        self.assertIn("miracle cure", matched_terms)
        self.assertIn("share before deleted", matched_terms)


class TestDataPipeline(unittest.TestCase):
    def test_prepare_and_family_disjoint_split(self):
        raw_df = pd.read_csv("data/raw/claims.csv")
        clean_df = prepare(raw_df)
        self.assertGreaterEqual(len(clean_df), 100)

        train, val, test = split(clean_df, seed=42)
        train_fams = set(train["claim_family"])
        val_fams = set(val["claim_family"])
        test_fams = set(test["claim_family"])

        # Crucial zero-leakage check
        self.assertEqual(len(train_fams.intersection(val_fams)), 0)
        self.assertEqual(len(train_fams.intersection(test_fams)), 0)
        self.assertEqual(len(val_fams.intersection(test_fams)), 0)


class TestFeatureExtractor(unittest.TestCase):
    def test_slang_feature_extractor(self):
        extractor = SlangLinguisticFeatureExtractor()
        texts = [
            "सनसनीखेज भंडाफोड़: तुरंत शेयर करें! 100% गारंटी!",
            "According to a peer-reviewed study in The Lancet, findings were confirmed.",
        ]
        feats = extractor.transform(texts)
        self.assertEqual(feats.shape[0], 2)
        self.assertGreater(feats.shape[1], 10)
        # First text has higher misinfo cues than second
        self.assertGreater(feats[0, 5], feats[1, 5])


class TestExplainabilitySuite(unittest.TestCase):
    def test_explainer_output(self):
        import joblib
        model_path = Path("models/hybrid_slang_logistic_regression.joblib")
        if not model_path.exists():
            self.skipTest("Model file not trained yet")
        model = joblib.load(model_path)
        explainer = MultilingualMisinformationExplainer(model)

        exp = explainer.explain("सनसनीखेज भंडाफोड़: गर्म पानी से कैंसर का चमत्कारी इलाज!")
        self.assertIn("label", exp)
        self.assertIn("confidence", exp)
        self.assertIn("token_attributions", exp)
        self.assertIn("slang_matches", exp)
        self.assertIn("faithfulness", exp)

        html = explainer.render_html(exp)
        self.assertIn("Token Attribution Heatmap", html)


class TestFastAPIEndpoints(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")

    def test_examples(self):
        res = self.client.get("/api/examples")
        self.assertEqual(res.status_code, 200)
        self.assertGreaterEqual(len(res.json()), 4)

    def test_predict_and_explain(self):
        payload = {
            "text": "सनसनीखेज भंडाफोड़: नींबू पानी से कैंसर का 100% चमत्कारी इलाज, तुरंत शेयर करें!",
            "language": "hi",
        }
        res = self.client.post("/api/predict", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("label", data)
        self.assertIn("confidence", data)

        res_exp = self.client.post("/api/explain", json=payload)
        self.assertEqual(res_exp.status_code, 200)
        exp_data = res_exp.json()
        self.assertEqual(exp_data["label"], "misinformation")
        self.assertGreater(len(exp_data["slang_matches"]), 0)

    def test_file_upload_and_german_translation(self):
        german_text = (
            "AUFGEDECKT: Die Lügenpresse und Systemmedien verheimlichen das Wundermittel!\n\n"
            "Zitronensaft mit Backpulver heilt Krebs vollständig. Sofort teilen bevor es gelöscht wird!"
        )
        res = self.client.post("/api/upload-file", data={"raw_text": german_text, "filename": "test.txt"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["overall_label"], "misinformation")
        self.assertIn("translated_document", data)
        self.assertIn("sentences", data)
        self.assertGreaterEqual(len(data["sentences"]), 1)

    def test_text_translator_endpoint(self):
        payload = {
            "text": "सनसनीखेज भंडाफोड़: तुरंत शेयर करें!",
            "source_lang": "hi",
            "target_lang": "en"
        }
        res = self.client.post("/api/translate-text", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("translated_text", data)
        self.assertEqual(data["source_lang"], "hi")
        self.assertEqual(data["target_lang"], "en")
        self.assertGreater(len(data["detected_slang"]), 0)


if __name__ == "__main__":
    unittest.main()
