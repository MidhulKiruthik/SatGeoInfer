"""Generate India grid-balanced Sentinel-2 collection and gap-fill plans.

This script is offline-safe and produces planning artifacts used by Phase 2:
- collection plan for all India grid cells
- optional expanded gap-fill plan based on sparse-cell audit
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np


LAT_MIN, LAT_MAX = 8.0, 37.0
LON_MIN, LON_MAX = 68.0, 97.5


@dataclass
class GridCellPlan:
    grid_cell: str
    lat: float
    lon: float
    target_images: int
    min_images: int
    status: str
    priority: str


def _state_hint(lat: float, lon: float) -> str:
    if lat >= 27.5:
        return "himalayan_north"
    if lon <= 73.5 and lat <= 29.0:
        return "desert_west"
    if lon >= 87.0 and lat >= 21.0:
        return "north_east"
    if lat <= 12.5:
        return "southern_coastal"
    return "mainland"


def _terrain_target_by_hint(hint: str) -> str:
    mapping = {
        "himalayan_north": "forest",
        "desert_west": "desert",
        "north_east": "forest",
        "southern_coastal": "coastal",
        "mainland": "rural_agri",
    }
    return mapping.get(hint, "rural_agri")


def _season_windows() -> list[dict[str, str]]:
    return [
        {"season": "pre_monsoon", "start": "2023-03-01", "end": "2023-05-31"},
        {"season": "monsoon", "start": "2023-06-01", "end": "2023-09-30"},
        {"season": "post_monsoon", "start": "2023-10-01", "end": "2023-11-30"},
        {"season": "winter", "start": "2023-12-01", "end": "2024-02-29"},
    ]


def _build_cells(grid_step: float, target_images: int, min_images: int) -> list[dict]:
    cells: list[dict] = []
    for lat in np.arange(LAT_MIN, LAT_MAX, grid_step):
        for lon in np.arange(LON_MIN, LON_MAX, grid_step):
            lat_v = float(round(lat, 3))
            lon_v = float(round(lon, 3))
            hint = _state_hint(lat_v, lon_v)
            terrain_target = _terrain_target_by_hint(hint)
            cell_id = f"lat_{lat_v:.1f}_lon_{lon_v:.1f}"

            plan = GridCellPlan(
                grid_cell=cell_id,
                lat=lat_v,
                lon=lon_v,
                target_images=target_images,
                min_images=min_images,
                status="pending_collection",
                priority="normal",
            )

            cells.append(
                {
                    **asdict(plan),
                    "terrain_target": terrain_target,
                    "region_hint": hint,
                    "bbox_buffer_km": 25,
                    "cloud_pct_max": 20,
                    "season_windows": _season_windows(),
                }
            )
    return cells


def _build_gap_fill_tasks(coverage: dict[str, int], default_target: int) -> list[dict]:
    tasks: list[dict] = []
    for cell, count in coverage.items():
        if int(count) >= default_target:
            continue
        missing = int(default_target) - int(count)
        priority = "high" if count == 0 else "medium"
        tasks.append(
            {
                "grid_cell": cell,
                "existing_images": int(count),
                "missing_images": int(max(missing, 0)),
                "priority": priority,
                "action": "collect_additional_dates",
            }
        )

    tasks.sort(key=lambda x: (x["existing_images"], -x["missing_images"]))
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Sentinel-2 collection planning artifacts")
    parser.add_argument("--grid-step", type=float, default=0.5, help="Grid size in degrees")
    parser.add_argument("--target-per-cell", type=int, default=10, help="Target images per cell")
    parser.add_argument("--min-per-cell", type=int, default=3, help="Minimum acceptable images per cell")
    parser.add_argument(
        "--coverage-path",
        type=str,
        default="data/coverage_map.json",
        help="Coverage map path (relative to ml-service)",
    )
    args = parser.parse_args()

    root = Path(__file__).parent.parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    cells = _build_cells(
        grid_step=float(args.grid_step),
        target_images=int(args.target_per_cell),
        min_images=int(args.min_per_cell),
    )
    collection_plan = {
        "generated_on": date.today().isoformat(),
        "grid_step": float(args.grid_step),
        "target_per_cell": int(args.target_per_cell),
        "min_per_cell": int(args.min_per_cell),
        "india_bounds": {
            "lat_min": LAT_MIN,
            "lat_max": LAT_MAX,
            "lon_min": LON_MIN,
            "lon_max": LON_MAX,
        },
        "total_cells": len(cells),
        "cells": cells,
    }

    plan_path = data_dir / "sentinel2_collection_plan.json"
    plan_path.write_text(json.dumps(collection_plan, indent=2), encoding="utf-8")

    coverage_path = root / args.coverage_path
    gap_fill_payload = {
        "generated_on": date.today().isoformat(),
        "target_per_cell": int(args.target_per_cell),
        "coverage_path": str(coverage_path),
        "tasks": [],
    }
    if coverage_path.exists():
        try:
            coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
            if isinstance(coverage, dict):
                gap_fill_payload["tasks"] = _build_gap_fill_tasks(coverage, int(args.target_per_cell))
        except Exception:
            gap_fill_payload["tasks"] = []

    gap_path = data_dir / "sentinel2_gap_fill_plan.json"
    gap_path.write_text(json.dumps(gap_fill_payload, indent=2), encoding="utf-8")

    print(f"Wrote collection plan: {plan_path}")
    print(f"Wrote gap-fill plan: {gap_path}")
    print(f"Total grid cells: {len(cells)}")
    print(f"Gap-fill tasks: {len(gap_fill_payload['tasks'])}")


if __name__ == "__main__":
    main()
