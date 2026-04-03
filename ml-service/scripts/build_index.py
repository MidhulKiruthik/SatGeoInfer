"""Build global + terrain FAISS indexes from fMoW split and local catalog."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
from datetime import date
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

sys.path.insert(0, str(Path(__file__).parent.parent))

from satgeoinfer.embedder import Embedder
from satgeoinfer.retriever import Retriever
from satgeoinfer.utils import fmow_image_id, fmow_site_id, is_india_record

def _grid_cell(lat: float, lon: float, step: float = 0.5) -> str:
    lat_bucket = round(float(lat) / step) * step
    lon_bucket = round(float(lon) / step) * step
    return f"lat_{lat_bucket:.1f}_lon_{lon_bucket:.1f}"


def _terrain_from_scene(scene_label: str) -> str:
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


def _season_from_split(split: str) -> str:
    mapping = {
        "train": "post_monsoon",
        "val": "winter",
        "test": "pre_monsoon",
    }
    return mapping.get(split, "unknown")


def _load_dataset(split: str, cache_dir: str, token: str | None):
    if importlib.util.find_spec("datasets") is None:
        return None

    datasets_mod = importlib.import_module("datasets")
    kwargs = {
        "path": "danielz01/fMoW",
        "split": split,
        "cache_dir": cache_dir,
    }
    if token:
        try:
            return datasets_mod.load_dataset(**kwargs, token=token)
        except TypeError:
            return datasets_mod.load_dataset(**kwargs, use_auth_token=token)
    return datasets_mod.load_dataset(**kwargs)


def build_index(
    split: str = "train",
    max_samples: int = 1500,
    india_only: bool = True,
    reset: bool = False,
    bootstrap_samples: bool = False,
    use_tta: bool = False,
    hf_token: str | None = None,
    cache_dir: str | None = None,
) -> dict:
    retriever = Retriever()
    data_dir = Path(__file__).parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    resolved_cache_dir = str(Path(cache_dir) if cache_dir else (data_dir / "fmow"))

    if reset:
        for stale in [
            data_dir / "catalog.json",
            data_dir / "coverage_map.json",
            data_dir / "coverage_audit.json",
        ]:
            if stale.exists():
                stale.unlink()
        # Keep an explicit empty catalog to avoid fallback sample bootstrap.
        if not bootstrap_samples:
            (data_dir / "catalog.json").write_text("[]", encoding="utf-8")
            (data_dir / "coverage_map.json").write_text("{}", encoding="utf-8")
        retriever = Retriever()

    if bootstrap_samples:
        bootstrap_count = retriever.build_sample_catalog()
        print(f"Bootstrapped sample catalog: {bootstrap_count} images")
    else:
        bootstrap_count = retriever.get_collection_size()
        print(f"Using existing catalog without sample bootstrap: {bootstrap_count} images")

    dataset = None
    try:
        dataset = _load_dataset(split=split, cache_dir=resolved_cache_dir, token=hf_token)
    except Exception as exc:
        print(f"Dataset load failed, fallback to current catalog only: {exc}")

    indexed = 0
    skipped_non_india = 0
    failed = 0
    scanned = 0
    new_entries: list[dict] = []

    if dataset is not None:
        print(f"Loaded split '{split}' with {len(dataset)} rows")
        embedder = Embedder(use_tta=use_tta)
        season = _season_from_split(split)

        for row in dataset:
            scanned += 1
            lat = float(row.get("lat", 0.0))
            lon = float(row.get("lon", 0.0))
            if india_only and not is_india_record(row):
                skipped_non_india += 1
                if scanned % 5000 == 0:
                    print(
                        f"Scanned={scanned} indexed={indexed} "
                        f"skipped_non_india={skipped_non_india} failed={failed}"
                    )
                continue

            image_id = fmow_image_id(row, default_prefix=f"{split}_{indexed}")
            scene = str(row.get("category") or row.get("label") or "unknown")
            country_code = str(row.get("country_code") or "")
            site_id = fmow_site_id(row)

            try:
                embedding = embedder.embed_with_tta(row["image"]) if use_tta else embedder.embed_image(row["image"])
                new_entries.append(
                    {
                        "image_id": image_id,
                        "embedding": embedding,
                        "lat": lat,
                        "lon": lon,
                        "scene_label": scene,
                        "terrain": _terrain_from_scene(scene),
                        "source": "fmow",
                        "season": season,
                        "acquisition_date": str(row.get("timestamp") or ""),
                        "grid_cell": _grid_cell(lat, lon),
                        "country_code": country_code,
                        "site_id": site_id,
                    }
                )
                indexed += 1
            except Exception:
                failed += 1

            if indexed % 100 == 0:
                print(
                    f"Scanned={scanned} indexed={indexed} "
                    f"skipped_non_india={skipped_non_india} failed={failed}"
                )

            if indexed >= max_samples:
                break

        retriever.store_many(new_entries)

    sizes = retriever.build_faiss_indexes(force_rebuild=True)

    report = {
        "date": date.today().isoformat(),
        "split": split,
        "max_samples": int(max_samples),
        "india_only": bool(india_only),
        "use_tta": bool(use_tta),
        "indexed": int(indexed),
        "scanned": int(scanned),
        "skipped_non_india": int(skipped_non_india),
        "failed": int(failed),
        "faiss_index_sizes": sizes,
        "catalog_size": retriever.get_collection_size(),
    }

    report_path = data_dir / "index_build_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Saved report: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build global + terrain FAISS indexes")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=1500)
    parser.add_argument("--all-regions", action="store_true", help="Do not restrict to India bounds")
    parser.add_argument("--reset", action="store_true", help="Reset existing catalog artifacts before indexing")
    parser.add_argument("--bootstrap-samples", action="store_true", help="Seed catalog from sample_images metadata")
    parser.add_argument("--use-tta", action="store_true", help="Use TTA while embedding dataset images")
    parser.add_argument("--batch-size", type=int, default=64, help="Compatibility arg (unused)")
    parser.add_argument("--hf-token", type=str, default=None, help="HF token for gated dataset")
    parser.add_argument("--cache-dir", type=str, default=None, help="Dataset cache directory")
    args = parser.parse_args()

    build_index(
        split=args.split,
        max_samples=args.max_samples,
        india_only=not args.all_regions,
        reset=args.reset,
        bootstrap_samples=args.bootstrap_samples,
        use_tta=args.use_tta,
        hf_token=args.hf_token,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
