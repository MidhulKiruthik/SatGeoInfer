"""Fit isotonic calibrator for confidence scores."""

import json
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression


def fit_and_save(raw_scores: list[float], errors_km: list[float], threshold_km: float = 50.0) -> dict:
    labels = (np.array(errors_km) < threshold_km).astype(float)
    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(raw_scores, labels)
    payload = {
        "x_thresholds": ir.X_thresholds_.tolist(),
        "y_thresholds": ir.y_thresholds_.tolist(),
        "threshold_km": threshold_km,
    }
    return payload


def _load_eval_pairs(eval_path: Path) -> tuple[list[float], list[float]]:
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    rows = payload.get("predictions", [])
    raw_scores = []
    errors_km = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if "raw_confidence_score" not in row or "error_km" not in row:
            continue
        raw_scores.append(float(row["raw_confidence_score"]))
        errors_km.append(float(row["error_km"]))
    return raw_scores, errors_km


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit isotonic confidence calibrator")
    parser.add_argument("--eval-json", type=str, default=None, help="Optional evaluation JSON with predictions list")
    parser.add_argument("--threshold-km", type=float, default=50.0, help="Target threshold for calibrated probability")
    args = parser.parse_args()

    raw_scores: list[float]
    errors_km: list[float]

    if args.eval_json:
        eval_path = Path(args.eval_json)
        raw_scores, errors_km = _load_eval_pairs(eval_path)
        if len(raw_scores) < 30:
            print("Not enough valid prediction rows in eval JSON; falling back to synthetic calibration.")
            raw_scores = np.linspace(0.1, 0.95, 200).tolist()
            errors_km = (220 * (1 - np.array(raw_scores)) + np.random.default_rng(42).normal(0, 12, 200)).clip(5, 400).tolist()
    else:
        raw_scores = np.linspace(0.1, 0.95, 200).tolist()
        errors_km = (220 * (1 - np.array(raw_scores)) + np.random.default_rng(42).normal(0, 12, 200)).clip(5, 400).tolist()

    payload = fit_and_save(raw_scores, errors_km, threshold_km=args.threshold_km)

    out_path = Path(__file__).parent.parent / "data" / "confidence_calibrator.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved calibrator: {out_path}")


if __name__ == "__main__":
    main()
