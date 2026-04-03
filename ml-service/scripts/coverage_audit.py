"""Coverage audit for India grid cells and sparse-region gap reporting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from satgeoinfer import create_retriever


LAT_MIN, LAT_MAX = 8.0, 37.0
LON_MIN, LON_MAX = 68.0, 97.5


def _all_grid_cells(step: float) -> list[str]:
    cells: list[str] = []
    for lat in np.arange(LAT_MIN, LAT_MAX, step):
        for lon in np.arange(LON_MIN, LON_MAX, step):
            cells.append(f"lat_{float(lat):.1f}_lon_{float(lon):.1f}")
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit coverage gaps for India retrieval index")
    parser.add_argument("--grid-step", type=float, default=0.5, help="Grid size in degrees")
    parser.add_argument("--min-per-cell", type=int, default=3, help="Sparse-cell threshold")
    parser.add_argument("--target-per-cell", type=int, default=10, help="Target images per cell")
    args = parser.parse_args()

    retriever = create_retriever()
    observed = retriever.get_coverage_map()
    expected_cells = _all_grid_cells(step=float(args.grid_step))

    missing_cells = []
    sparse_cells = []
    healthy_cells = 0
    gap_fill_tasks = []

    for cell in expected_cells:
        count = int(observed.get(cell, 0))
        if count == 0:
            missing_cells.append(cell)
        if count < int(args.min_per_cell):
            sparse_cells.append((cell, count))
            gap_fill_tasks.append(
                {
                    "grid_cell": cell,
                    "existing_images": count,
                    "missing_to_min": max(int(args.min_per_cell) - count, 0),
                    "missing_to_target": max(int(args.target_per_cell) - count, 0),
                    "priority": "high" if count == 0 else "medium",
                }
            )
        else:
            healthy_cells += 1

    sparse_cells.sort(key=lambda x: x[1])
    gap_fill_tasks.sort(key=lambda x: (x["existing_images"], -x["missing_to_target"]))

    report = {
        "grid_step": float(args.grid_step),
        "min_per_cell": int(args.min_per_cell),
        "target_per_cell": int(args.target_per_cell),
        "expected_total_cells": len(expected_cells),
        "observed_cells": len(observed),
        "healthy_cells": healthy_cells,
        "sparse_cells": len(sparse_cells),
        "missing_cells": len(missing_cells),
        "sparse_ratio": len(sparse_cells) / len(expected_cells) if expected_cells else 0.0,
        "missing_ratio": len(missing_cells) / len(expected_cells) if expected_cells else 0.0,
        "top_sparse_examples": [
            {"grid_cell": cell, "count": count}
            for cell, count in sparse_cells[:50]
        ],
        "gap_fill_tasks": gap_fill_tasks,
    }

    out_dir = Path(__file__).parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "coverage_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    gap_path = out_dir / "coverage_gap_fill_tasks.json"
    gap_path.write_text(json.dumps(gap_fill_tasks, indent=2), encoding="utf-8")

    print(json.dumps({
        "expected_total_cells": report["expected_total_cells"],
        "observed_cells": report["observed_cells"],
        "sparse_cells": report["sparse_cells"],
        "missing_cells": report["missing_cells"],
    }, indent=2))
    print(f"Saved: {out_path}")
    print(f"Saved: {gap_path}")


if __name__ == "__main__":
    main()
