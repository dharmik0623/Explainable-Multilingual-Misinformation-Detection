"""Augment multilingual dataset with neural English translations and confidence scores.

Generates data/processed/claims_translated.csv using parallel thread execution.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.translation.translator import GLOBAL_TRANSLATOR


def process_single_row(row: tuple) -> dict:
    idx, data = row
    cid = data.get("claim_id", f"clm-{idx:04d}")
    orig_text = str(data["text"]).strip()
    lang = str(data.get("language", "en")).strip()
    label = str(data.get("label", "reliable")).strip()
    fam = str(data.get("claim_family", "default_family")).strip()

    if lang == "en":
        trans_text = orig_text
        conf = 1.0
    else:
        res = GLOBAL_TRANSLATOR.translate(orig_text, source_lang=lang, target_lang="en")
        trans_text = res.get("translated_text", orig_text)
        conf = res.get("confidence", 0.95)

    return {
        "claim_id": cid,
        "original_text": orig_text,
        "language": lang,
        "translated_text": trans_text,
        "translation_confidence": round(float(conf), 3),
        "label": label,
        "claim_family": fam,
    }


def augment_claims_dataset(
    input_csv: str = "data/raw/claims.csv",
    output_csv: str = "data/processed/claims_translated.csv",
    max_workers: int = 6,
) -> pd.DataFrame:
    in_path = Path(input_csv)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        raise FileNotFoundError(f"Input dataset not found at {in_path}")

    df = pd.read_csv(in_path)
    print(f"Loaded {len(df)} claims from {input_csv}. Starting parallel neural translation...", flush=True)

    rows = list(df.iterrows())
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        records = list(executor.map(process_single_row, rows))

    out_df = pd.DataFrame(records)
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Successfully generated {out_path} with {len(out_df)} records.", flush=True)
    return out_df


if __name__ == "__main__":
    augment_claims_dataset()
