"""CLI: run the full IncidentLens experiment pipeline.

    python scripts/run_experiments.py --config configs/experiment_default.yaml
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from incidentlens.pipeline import run  # noqa: E402
from incidentlens.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "experiment_default.yaml"))
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    config = load_config(args.config)
    now = datetime.now()
    run_id = args.run_id or f"run_{now:%Y%m%d_%H%M%S}"
    result = run(config, run_id=run_id, timestamp=now.isoformat())

    print(f"\nRun complete -> {result['out_dir']}")
    m = result["metrics"]
    if not m.empty:
        cols = ["window_k", "target", "model", "auroc", "auprc", "f1", "recall"]
        head = m[m["target"] == "difficult_incident"][cols].sort_values(["window_k", "auprc"], ascending=[True, False])
        print("\n=== difficult_incident (by window, top by AUPRC) ===")
        print(head.to_string(index=False))


if __name__ == "__main__":
    main()
