"""Generate terrain labels for catalog entries using manual map + proxy heuristics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TERRAINS = {"urban", "rural_agri", "desert", "forest", "coastal"}


def _infer_terrain(scene_label: str) -> str:
    label = (scene_label or "").lower()
    if any(token in label for token in ["airport", "building", "residential", "industrial", "urban", "stadium"]):
        return "urban"
    if any(token in label for token in ["forest", "wood", "jungle", "tree"]):
        return "forest"
    if any(token in label for token in ["desert", "sand", "arid"]):
        return "desert"
    if any(token in label for token in ["coast", "beach", "port", "harbor", "sea", "water", "aquaculture"]):
        return "coastal"
    return "rural_agri"


def _read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Label terrain for catalog entries")
    parser.add_argument("--catalog", type=str, default="data/catalog.json", help="Catalog JSON path")
    parser.add_argument(
        "--manual-map",
        type=str,
        default="data/terrain_manual_labels.json",
        help="Optional manual labels JSON mapping image_id -> terrain",
    )
    args = parser.parse_args()

    root = Path(__file__).parent.parent
    catalog_path = root / args.catalog
    manual_path = root / args.manual_map

    catalog = _read_json(catalog_path, [])
    if not isinstance(catalog, list):
        raise ValueError(f"Catalog must be a list: {catalog_path}")

    manual_map = _read_json(manual_path, {})
    if not isinstance(manual_map, dict):
        manual_map = {}

    updated = 0
    proxy_labeled = 0
    manual_labeled = 0
    unknown_manual = 0

    for item in catalog:
        image_id = str(item.get("image_id", ""))
        manual_terrain = manual_map.get(image_id)
        terrain = None

        if isinstance(manual_terrain, str) and manual_terrain in TERRAINS:
            terrain = manual_terrain
            manual_labeled += 1
        elif manual_terrain is not None:
            unknown_manual += 1

        if terrain is None:
            terrain = _infer_terrain(str(item.get("scene_label", "")))
            proxy_labeled += 1

        if item.get("terrain") != terrain:
            item["terrain"] = terrain
            updated += 1

    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    summary = {
        "catalog_path": str(catalog_path),
        "items": len(catalog),
        "updated": updated,
        "manual_labeled": manual_labeled,
        "proxy_labeled": proxy_labeled,
        "invalid_manual_labels": unknown_manual,
    }

    out_path = root / "data" / "terrain_label_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
