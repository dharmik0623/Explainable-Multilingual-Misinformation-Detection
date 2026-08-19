"""Validate and normalize an annotated claim dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from src.data.normalizer import normalize_text

REQUIRED_COLUMNS = {"claim_id", "text", "language", "label", "source", "claim_family"}
SUPPORTED_LANGUAGES = {"en", "hi", "te", "de"}
SUPPORTED_LABELS = {"reliable", "misinformation"}


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    clean = frame.copy()
    for column in clean.columns:
        clean[column] = clean[column].astype(str).str.strip()
    if clean["claim_id"].duplicated().any():
        raise ValueError("claim_id values must be unique.")
    # Apply multilingual text normalization while preserving casing for entity recognition
    clean["text"] = clean["text"].apply(lambda t: normalize_text(t, preserve_case=True))
    if clean["text"].eq("").any():
        raise ValueError("Empty claim text is not allowed.")
    unknown_languages = set(clean["language"]) - SUPPORTED_LANGUAGES
    unknown_labels = set(clean["label"]) - SUPPORTED_LABELS
    if unknown_languages:
        raise ValueError(f"Unsupported language codes: {sorted(unknown_languages)}")
    if unknown_labels:
        raise ValueError(f"Unsupported labels: {sorted(unknown_labels)}")
    return clean.drop_duplicates(subset=["text", "language"]).sort_values("claim_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepared = prepare(pd.read_csv(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(args.output, index=False)
    print(f"Prepared {len(prepared)} claims at {args.output}")


if __name__ == "__main__":
    main()
