"""Create reproducible family-disjoint train/validation/test splits."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split(frame: pd.DataFrame, seed: int = 42):
    if frame["claim_family"].nunique() < 3:
        raise ValueError("Need at least three claim families for disjoint splits.")
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, held_idx = next(first.split(frame, groups=frame["claim_family"]))
    train, held = frame.iloc[train_idx], frame.iloc[held_idx]
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_idx, test_idx = next(second.split(held, groups=held["claim_family"]))
    return train, held.iloc[val_idx], held.iloc[test_idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(("train", "validation", "test"), split(pd.read_csv(args.input), args.seed)):
        frame.to_csv(args.output_dir / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)} claims; {frame.claim_family.nunique()} families")


if __name__ == "__main__":
    main()
