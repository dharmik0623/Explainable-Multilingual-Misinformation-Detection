"""Explainability engine providing token attributions, slang detection, and faithfulness metrics."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from sklearn.pipeline import Pipeline

from src.data.normalizer import normalize_text, tokenize_multilingual
from src.explainability.faithfulness import evaluate_faithfulness
from src.features.slang_lexicons import match_slang_in_text
from src.features.translator import lookup_token_meaning


class MultilingualMisinformationExplainer:
    """End-to-end explainability engine for multilingual misinformation models."""

    def __init__(self, model_pipeline: Any) -> None:
        self.pipeline = model_pipeline
        # Identify classes
        if hasattr(self.pipeline, "classes_"):
            self.classes = list(self.pipeline.classes_)
        elif hasattr(self.pipeline, "named_steps") and hasattr(self.pipeline.named_steps.get("model"), "classes_"):
            self.classes = list(self.pipeline.named_steps["model"].classes_)
        else:
            self.classes = ["misinformation", "reliable"]

        # Ensure misinformation is class index 0 or check index
        self.misinfo_idx = self.classes.index("misinformation") if "misinformation" in self.classes else 0
        self.reliable_idx = self.classes.index("reliable") if "reliable" in self.classes else 1

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return probability estimates for input texts."""
        if hasattr(self.pipeline, "predict_proba"):
            return self.pipeline.predict_proba(texts)
        elif hasattr(self.pipeline, "decision_function"):
            decision = self.pipeline.decision_function(texts)
            # Sigmoid scaling
            if decision.ndim == 1:
                prob_pos = 1.0 / (1.0 + np.exp(-decision))
                return np.column_stack([1.0 - prob_pos, prob_pos])
            else:
                exp_d = np.exp(decision - np.max(decision, axis=1, keepdims=True))
                return exp_d / np.sum(exp_d, axis=1, keepdims=True)
        else:
            # Fallback
            preds = self.pipeline.predict(texts)
            res = []
            for p in preds:
                res.append([1.0, 0.0] if p == self.classes[0] else [0.0, 1.0])
            return np.array(res)

    def explain(self, text: str, language: Optional[str] = None) -> Dict[str, Any]:
        """Generate comprehensive explanation for a single claim."""
        norm_text = normalize_text(text, preserve_case=True)
        tokens = tokenize_multilingual(norm_text)
        if not tokens:
            return {
                "text": text,
                "label": "reliable",
                "confidence": 0.5,
                "token_attributions": [],
                "slang_matches": [],
                "faithfulness": {},
                "summary": "Empty text provided.",
            }

        # 1. Prediction
        probs = self.predict_proba([norm_text])[0]
        pred_idx = int(np.argmax(probs))
        predicted_label = self.classes[pred_idx]
        confidence = float(probs[pred_idx])
        misinfo_risk = float(probs[self.misinfo_idx])

        # 2. Native Slang & Rhetorical Marker Extraction
        slang_matches = match_slang_in_text(norm_text, language=language)

        # 3. Model-Agnostic Perturbation Feature Attribution (Leave-One-Out Token Salience)
        base_misinfo_prob = misinfo_risk
        token_scores: List[Dict[str, Any]] = []

        if len(tokens) == 1:
            token_scores.append({
                "token": tokens[0],
                "attribution": 1.0 if predicted_label == "misinformation" else -1.0,
                "score": round(misinfo_risk, 4),
            })
        else:
            perturbed_texts = []
            for i in range(len(tokens)):
                subset = tokens[:i] + tokens[i + 1 :]
                perturbed_texts.append(" ".join(subset) if subset else " ")

            pert_probs = self.predict_proba(perturbed_texts)
            for tok, pert_p in zip(tokens, pert_probs):
                pert_misinfo_p = float(pert_p[self.misinfo_idx])
                # Positive delta means deleting this token REDUCED misinfo risk -> token pushes toward misinfo
                delta = base_misinfo_prob - pert_misinfo_p
                token_scores.append({
                    "token": tok,
                    "attribution": float(delta),
                    "score": round(delta, 4),
                })

        # Normalize attributions for clear heatmap rendering and attach translation glosses
        max_abs = max([abs(t["attribution"]) for t in token_scores] + [1e-5])
        for t in token_scores:
            t["normalized_weight"] = round(float(t["attribution"] / max_abs), 4)
            t["meaning_info"] = lookup_token_meaning(t["token"], language=language)

        # 4. Ranked tokens for faithfulness evaluation
        ranked_for_misinfo = sorted(
            token_scores,
            key=lambda x: x["attribution"] if predicted_label == "misinformation" else -x["attribution"],
            reverse=True,
        )
        ranked_token_strs = [t["token"] for t in ranked_for_misinfo]

        # 5. Faithfulness Metrics
        faithfulness = evaluate_faithfulness(
            self.predict_proba,
            norm_text,
            ranked_token_strs,
            k_list=(1, 3, 5),
        )

        # 6. Generate human-readable explanation summary
        summary = self._generate_summary(
            predicted_label,
            confidence,
            misinfo_risk,
            slang_matches,
            ranked_token_strs[:3],
        )

        return {
            "text": norm_text,
            "label": predicted_label,
            "confidence": round(confidence, 4),
            "misinformation_risk_score": round(misinfo_risk, 4),
            "token_attributions": token_scores,
            "slang_matches": slang_matches,
            "faithfulness": faithfulness,
            "summary": summary,
        }

    def _generate_summary(
        self,
        label: str,
        confidence: float,
        misinfo_risk: float,
        slang_matches: List[Dict[str, Any]],
        top_tokens: List[str],
    ) -> str:
        """Construct natural language explanation synthesis."""
        pct = int(confidence * 100)
        risk_pct = int(misinfo_risk * 100)

        slang_terms = [m["matched_lexicon_term"] for m in slang_matches]
        slang_str = ", ".join(f"'{t}'" for t in slang_terms[:4])

        if label == "misinformation":
            reasons = []
            if slang_matches:
                reasons.append(f"detected {len(slang_matches)} viral/sensational marker(s) including {slang_str}")
            if top_tokens:
                reasons.append(f"high lexical salience on cue words: {', '.join(top_tokens)}")
            reason_text = " and ".join(reasons) if reasons else "characteristic patterns of unverified claims"
            return (
                f"Flagged as MISINFORMATION ({pct}% confidence, {risk_pct}% risk). "
                f"The classifier identified {reason_text}."
            )
        else:
            reasons = []
            rel_slang = [m["matched_lexicon_term"] for m in slang_matches if m["polarity"] == "reliable"]
            if rel_slang:
                reasons.append(f"verified institutional/evidence citations ({', '.join(rel_slang[:3])})")
            if top_tokens:
                reasons.append(f"salience on factual discourse terms: {', '.join(top_tokens)}")
            reason_text = " and ".join(reasons) if reasons else "formal verification and factual phrasing"
            return (
                f"Classified as RELIABLE ({pct}% confidence). "
                f"The model detected {reason_text}."
            )

    def render_html(self, explanation: Dict[str, Any]) -> str:
        """Generate styled HTML fragment for visual explainability."""
        tokens = explanation["token_attributions"]
        label = explanation["label"]
        conf = explanation["confidence"]
        risk = explanation["misinformation_risk_score"]
        slang_matches = explanation["slang_matches"]

        # Color mapping for token weights:
        # positive weight -> red (misinfo), negative weight -> green (reliable)
        heatmap_spans = []
        for t in tokens:
            weight = t.get("normalized_weight", 0.0)
            token_str = t["token"]
            if weight > 0.05:
                # Red intensity
                alpha = min(abs(weight) * 0.7 + 0.15, 0.9)
                bg = f"rgba(239, 68, 68, {alpha:.2f})"
                color = "#ffffff" if alpha > 0.5 else "#1f2937"
            elif weight < -0.05:
                # Green intensity
                alpha = min(abs(weight) * 0.7 + 0.15, 0.9)
                bg = f"rgba(16, 185, 129, {alpha:.2f})"
                color = "#ffffff" if alpha > 0.5 else "#1f2937"
            else:
                bg = "rgba(243, 244, 246, 0.6)"
                color = "#374151"

            tooltip = f"Token: {token_str} | Attribution: {t['score']:+.3f}"
            span = (
                f'<span title="{tooltip}" style="background-color:{bg}; color:{color}; '
                f'padding:2px 6px; margin:2px; border-radius:4px; font-weight:500; display:inline-block;">'
                f'{token_str}</span>'
            )
            heatmap_spans.append(span)

        heatmap_html = " ".join(heatmap_spans)

        # Slang badges
        slang_badges = []
        for m in slang_matches:
            badge_color = "#ef4444" if m["polarity"] == "misinformation" else "#10b981"
            badge = (
                f'<div style="border-left: 3px solid {badge_color}; background:#f9fafb; padding:8px 12px; margin-bottom:6px; border-radius:4px;">'
                f'<strong>{m["term"]}</strong> <span style="font-size:11px; background:#e5e7eb; padding:2px 6px; border-radius:10px; margin-left:6px;">{m["category"].replace("_", " ")}</span>'
                f'<div style="font-size:12px; color:#4b5563; margin-top:2px;">{m["gloss"]}</div>'
                f'</div>'
            )
            slang_badges.append(badge)

        slang_html = "".join(slang_badges) if slang_badges else "<div style='color:#6b7280; font-size:13px;'>No specific slang markers identified.</div>"

        html = f"""
        <div style="font-family:system-ui, -apple-system, sans-serif; line-height:1.5; color:#111827;">
            <div style="margin-bottom:16px;">
                <div style="font-size:18px; font-weight:700; color:{'#dc2626' if label=='misinformation' else '#059669'};">
                    Prediction: {label.upper()} ({int(conf*100)}% Confidence)
                </div>
                <div style="font-size:13px; color:#4b5563; margin-top:4px;">{explanation['summary']}</div>
            </div>

            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:14px; margin-bottom:16px;">
                <div style="font-size:13px; font-weight:600; text-transform:uppercase; color:#64748b; margin-bottom:8px;">
                    Token Attribution Heatmap (Red = Misinformation Driver, Green = Reliable Driver)
                </div>
                <div style="font-size:15px; line-height:2.0;">
                    {heatmap_html}
                </div>
            </div>

            <div style="border:1px solid #e5e7eb; border-radius:8px; padding:14px; margin-bottom:16px;">
                <div style="font-size:13px; font-weight:600; text-transform:uppercase; color:#64748b; margin-bottom:8px;">
                    Native Slang & Rhetorical Triggers Detected ({len(slang_matches)})
                </div>
                {slang_html}
            </div>

            <div style="background:#f0fdf4; border:1px solid #bbf7d0; border-radius:8px; padding:12px; font-size:13px;">
                <strong>Explanation Faithfulness (Deletion Drop):</strong> Top-1 Drop: {explanation['faithfulness'].get('deletion_drop_top_1', 0.0):+.3f} |
                Top-3 Drop: {explanation['faithfulness'].get('deletion_drop_top_3', 0.0):+.3f} |
                Top-5 Drop: {explanation['faithfulness'].get('deletion_drop_top_5', 0.0):+.3f}
            </div>
        </div>
        """
        return html
