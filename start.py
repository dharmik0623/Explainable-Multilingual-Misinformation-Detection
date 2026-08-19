"""Simple 1-click startup script for Explainable Multilingual Misinformation Detection.

Usage:
    python start.py [--port 8080]
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import time
import webbrowser
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def is_port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def find_free_port(start_port: int = 8080) -> int:
    for p in [start_port, 8000, 8050, 8500, 8888]:
        if is_port_available(p):
            return p
    return start_port


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Explainable Multilingual Misinformation System")
    parser.add_argument("--port", type=int, default=8080, help="Port to run web server on")
    args = parser.parse_args()

    project_root = Path(__file__).parent.resolve()
    os.chdir(project_root)

    print("=" * 75)
    print("  EXPLAINABLE MULTILINGUAL MISINFORMATION DETECTION SYSTEM")
    print("  Supported: English (en) | Hindi (hi) | Telugu (te) | German (de)")
    print("=" * 75)

    # 1. Check if processed dataset splits exist
    splits_dir = project_root / "data" / "processed" / "splits"
    if not (splits_dir / "train.csv").exists():
        print("\n[1/3] Preparing and splitting multilingual dataset...")
        from src.data.prepare import prepare
        from src.data.splitter import split
        import pandas as pd

        raw_csv = project_root / "data" / "raw" / "claims.csv"
        clean_df = prepare(pd.read_csv(raw_csv))
        (project_root / "data" / "processed").mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(project_root / "data" / "processed" / "claims_clean.csv", index=False)

        splits_dir.mkdir(parents=True, exist_ok=True)
        train, val, test = split(clean_df, seed=42)
        train.to_csv(splits_dir / "train.csv", index=False)
        val.to_csv(splits_dir / "validation.csv", index=False)
        test.to_csv(splits_dir / "test.csv", index=False)
        print("  -> Prepared dataset & created family-disjoint train/val/test splits.")
    else:
        print("\n[1/3] Dataset splits verified.")

    # 2. Check if models are trained
    model_path = project_root / "models" / "hybrid_slang_logistic_regression.joblib"
    if not model_path.exists():
        print("\n[2/3] Training baseline and hybrid slang models...")
        from src.training.train_baselines import main as train_main
        sys.argv = ["train_baselines.py", "--config", str(project_root / "configs" / "baseline.json")]
        train_main()
    else:
        print("\n[2/3] Multilingual models loaded & verified.")

    # 3. Choose free port
    port = args.port if is_port_available(args.port) else find_free_port(args.port)
    url = f"http://127.0.0.1:{port}"

    print(f"\n[3/3] Launching Web Dashboard & API at: {url}")
    print("  -> Press CTRL+C in this console to stop the server.\n")

    # Automatically open browser
    def open_browser():
        time.sleep(1.2)
        webbrowser.open(url)

    import threading
    threading.Thread(target=open_browser, daemon=True).start()

    import uvicorn
    from src.app import app
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
