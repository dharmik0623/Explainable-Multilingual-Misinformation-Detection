"""Unit tests for SlangLinguisticFeatureExtractor and bilingual feature extraction."""
from __future__ import annotations

import unittest
import numpy as np

from src.features.feature_extractor import SlangLinguisticFeatureExtractor, create_hybrid_feature_union


class TestFeatureExtractorModule(unittest.TestCase):
    def test_monolingual_feature_extraction(self):
        extractor = SlangLinguisticFeatureExtractor(translate_to_english=False)
        texts = [
            "सनसनीखेज भंडाफोड़: तुरंत शेयर करें!",
            "According to a peer-reviewed study in The Lancet, findings were confirmed.",
        ]
        feats = extractor.transform(texts)
        self.assertEqual(feats.shape[0], 2)
        self.assertEqual(feats.shape[1], 19)
        # Misinfo cues in text 0 should be greater than text 1
        self.assertGreater(feats[0, 5], feats[1, 5])

    def test_bilingual_feature_extraction(self):
        extractor = SlangLinguisticFeatureExtractor(translate_to_english=True)
        texts = [
            "सनसनीखेज भंडाफोड़: गर्म पानी से कैंसर का चमत्कारी इलाज!",
        ]
        feats = extractor.transform(texts)
        self.assertEqual(feats.shape[0], 1)
        # Bilingual features concatenate original (19) + translated (19) = 38
        self.assertEqual(feats.shape[1], 38)

    def test_hybrid_feature_union(self):
        union = create_hybrid_feature_union()
        train_texts = [
            "AUFGEDECKT: Die Lügenpresse verheimlicht das Wundermittel!",
            "Official statement confirmed all data.",
        ]
        X = union.fit_transform(train_texts)
        self.assertEqual(X.shape[0], 2)
        self.assertGreater(X.shape[1], 100)


if __name__ == "__main__":
    unittest.main()
