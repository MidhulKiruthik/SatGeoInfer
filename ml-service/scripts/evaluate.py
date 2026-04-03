"""Evaluation script for satellite geolocation accuracy metrics."""

import argparse
import importlib
import sys
import json
import time
import os
from pathlib import Path
from typing import Optional
from collections import defaultdict
import importlib.util

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from satgeoinfer.embedder import Embedder
from satgeoinfer.retriever import Retriever
from satgeoinfer.pipeline import SatGeoInfer
from satgeoinfer.confidence import geographic_inference
from satgeoinfer.utils import fmow_image_id, fmow_site_id, is_india_record


def _haversine_km(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    lat1, lon1 = np.radians(point_a)
    lat2, lon2 = np.radians(point_b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * 6371.0 * np.arcsin(np.sqrt(a)))


def compute_geolocation_error(pred_lat: float, pred_lon: float, true_lat: float, true_lon: float) -> float:
    """Compute haversine distance between predicted and true location."""
    return _haversine_km((pred_lat, pred_lon), (true_lat, true_lon))


def compute_accuracy_at_threshold(errors: list[float], threshold_km: float) -> float:
    """Compute accuracy (fraction of predictions within threshold)."""
    if not errors:
        return 0.0
    return sum(1 for e in errors if e <= threshold_km) / len(errors)


def compute_median_error(errors: list[float]) -> float:
    """Compute median geolocation error."""
    if not errors:
        return float('inf')
    return float(np.median(errors))


def compute_mean_error(errors: list[float]) -> float:
    """Compute mean geolocation error."""
    if not errors:
        return float('inf')
    return float(np.mean(errors))


def compute_percentile_error(errors: list[float], percentile: float) -> float:
    """Compute percentile of geolocation errors."""
    if not errors:
        return float('inf')
    return float(np.percentile(errors, percentile))


def evaluate_pipeline(
    pipeline: SatGeoInfer,
    dataset,
    sample_size: Optional[int] = None,
    exclude_ids: Optional[set] = None,
    india_only: bool = True,
    collect_predictions: bool = False,
    seed: int = 42,
    dedupe_sites: bool = True,
) -> dict:
    """Evaluate pipeline on dataset.
    
    Args:
        pipeline: SatGeoInfer pipeline instance
        dataset: HuggingFace dataset
        sample_size: Number of samples to evaluate (None for all)
        exclude_ids: Set of image IDs to exclude (e.g., training data)
        
    Returns:
        Dictionary of evaluation metrics
    """
    errors = []
    confidence_correct = defaultdict(list)
    confidence_counts = defaultdict(int)
    scene_errors = defaultdict(list)
    scene_counts = defaultdict(int)
    terrain_errors = defaultdict(list)
    terrain_counts = defaultdict(int)
    region_errors = defaultdict(list)
    region_counts = defaultdict(int)
    conf_scores = []
    conf_hits_50 = []
    conf_hits_100 = []
    predictions: list[dict] = []
    seen_sites: set[str] = set()
    
    rng = np.random.default_rng(int(seed))
    is_map_style = hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__")
    if is_map_style:
        if india_only or dedupe_sites or exclude_ids:
            eligible_indices = []
            preseen_sites: set[str] = set()
            for idx in range(len(dataset)):
                example = dataset[idx]
                image_id = fmow_image_id(example, default_prefix=f"test_{idx}")
                site_id = fmow_site_id(example)

                if exclude_ids and image_id in exclude_ids:
                    continue
                if india_only and not is_india_record(example):
                    continue
                if dedupe_sites and site_id in preseen_sites:
                    continue

                preseen_sites.add(site_id)
                eligible_indices.append(idx)
        else:
            eligible_indices = list(range(len(dataset)))

        if sample_size and sample_size < len(eligible_indices):
            indices = rng.choice(eligible_indices, size=int(sample_size), replace=False).tolist()
        else:
            indices = eligible_indices
        print(f"Evaluating {len(indices)} samples...")
        example_iter = ((i, dataset[i]) for i in indices)
    else:
        target = sample_size or 500
        print(f"Evaluating up to {target} streamed samples...")
        def _stream_iter():
            count = 0
            for i, ex in enumerate(dataset):
                if count >= target:
                    break
                yield i, ex
                count += 1
        example_iter = _stream_iter()

    processed = 0

    for i, example in example_iter:
        processed += 1
        image_id = fmow_image_id(example, default_prefix=f"test_{i}")
        site_id = fmow_site_id(example)
        
        if exclude_ids and image_id in exclude_ids:
            continue
        
        true_lat = example['lat']
        true_lon = example['lon']

        if india_only and not is_india_record(example):
            continue

        if dedupe_sites and site_id in seen_sites:
            continue
        seen_sites.add(site_id)
        
        try:
            result = pipeline.infer_from_image(example['image'])
            
            if result['status'] == 'success':
                pred_lat = result['centroid_lat']
                pred_lon = result['centroid_lon']
                error = compute_geolocation_error(pred_lat, pred_lon, true_lat, true_lon)
                errors.append(error)

                if collect_predictions:
                    predictions.append(
                        {
                            "image_id": str(image_id),
                            "lat_true": float(true_lat),
                            "lon_true": float(true_lon),
                            "lat_pred": float(pred_lat),
                            "lon_pred": float(pred_lon),
                            "error_km": float(error),
                            "raw_confidence_score": float(result.get("raw_confidence_score", result.get("confidence_score", 0.0))),
                            "confidence_score": float(result.get("confidence_score", 0.0)),
                            "confidence_level": str(result.get("confidence_level", "unknown")),
                            "terrain": str(result.get("terrain", "unknown")),
                            "site_id": site_id,
                        }
                    )
                
                confidence = result['confidence_level']
                confidence_counts[confidence] += 1
                conf_scores.append(float(result.get("confidence_score", 0.0)))
                conf_hits_50.append(1.0 if error <= 50.0 else 0.0)
                conf_hits_100.append(1.0 if error <= 100.0 else 0.0)
                
                if error <= 100:
                    confidence_correct[confidence].append(1)
                else:
                    confidence_correct[confidence].append(0)

                terrain_name = str(result.get("terrain", "unknown"))
                terrain_counts[terrain_name] += 1
                terrain_errors[terrain_name].append(error)

                region_name = str(result.get("region") or "unknown")
                region_counts[region_name] += 1
                region_errors[region_name].append(error)
                
                scene = example.get('category', example.get('label', 'unknown'))
                scene_counts[scene] += 1
                scene_errors[scene].append(error)
                
        except Exception as e:
            continue
    
    if not errors:
        return {
            "status": "no_valid_predictions",
            "num_samples": processed
        }
    
    thresholds = [25, 50, 100, 200, 500, 1000]
    accuracy_at_threshold = {
        f"acc@{t}km": compute_accuracy_at_threshold(errors, t)
        for t in thresholds
    }
    
    metrics = {
        "num_predictions": len(errors),
        "mean_error_km": compute_mean_error(errors),
        "median_error_km": compute_median_error(errors),
        "p75_error_km": compute_percentile_error(errors, 75),
        "p90_error_km": compute_percentile_error(errors, 90),
        "p95_error_km": compute_percentile_error(errors, 95),
        **accuracy_at_threshold
    }
    
    confidence_accuracy = {}
    for conf, correct in confidence_correct.items():
        if correct:
            confidence_accuracy[f"acc@{conf}"] = sum(correct) / len(correct)
    metrics["confidence_accuracy"] = confidence_accuracy
    
    metrics["confidence_distribution"] = dict(confidence_counts)
    
    if len(scene_errors) > 0:
        scene_metrics = {
            scene: {
                "count": scene_counts[scene],
                "mean_error_km": compute_mean_error(errs),
                "median_error_km": compute_median_error(errs)
            }
            for scene, errs in scene_errors.items()
            if scene_counts[scene] >= 5
        }
        metrics["scene_metrics"] = scene_metrics

    terrain_metrics = {
        terrain: {
            "count": terrain_counts[terrain],
            "mean_error_km": compute_mean_error(errs),
            "median_error_km": compute_median_error(errs),
        }
        for terrain, errs in terrain_errors.items()
        if terrain_counts[terrain] >= 3
    }
    metrics["terrain_metrics"] = terrain_metrics

    region_metrics = {
        region: {
            "count": region_counts[region],
            "mean_error_km": compute_mean_error(errs),
            "median_error_km": compute_median_error(errs),
        }
        for region, errs in region_errors.items()
        if region_counts[region] >= 3
    }
    metrics["region_metrics"] = region_metrics

    if conf_scores:
        conf_scores_arr = np.asarray(conf_scores, dtype=float)
        hit_50_arr = np.asarray(conf_hits_50, dtype=float)
        hit_100_arr = np.asarray(conf_hits_100, dtype=float)
        metrics["calibration"] = {
            "ece_50km": _expected_calibration_error(conf_scores_arr, hit_50_arr, bins=10),
            "ece_100km": _expected_calibration_error(conf_scores_arr, hit_100_arr, bins=10),
            "brier_50km": float(np.mean((conf_scores_arr - hit_50_arr) ** 2)),
            "brier_100km": float(np.mean((conf_scores_arr - hit_100_arr) ** 2)),
        }

    if collect_predictions:
        metrics["predictions"] = predictions
    
    return metrics


def _expected_calibration_error(confidence: np.ndarray, outcomes: np.ndarray, bins: int = 10) -> float:
    if confidence.size == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(confidence.size)
    ece = 0.0
    for i in range(bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == bins - 1:
            mask = (confidence >= lo) & (confidence <= hi)
        else:
            mask = (confidence >= lo) & (confidence < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(outcomes[mask]))
        conf = float(np.mean(confidence[mask]))
        weight = float(np.sum(mask)) / total
        ece += abs(acc - conf) * weight
    return float(ece)


def compare_strategies(
    dataset,
    sample_size: int = 100,
    exclude_ids: Optional[set] = None,
    india_only: bool = True,
    collect_predictions: bool = False,
    seed: int = 42,
    dedupe_sites: bool = True,
) -> dict:
    """Compare different inference strategies.
    
    Args:
        dataset: HuggingFace dataset
        sample_size: Number of samples to evaluate
        exclude_ids: Set of image IDs to exclude
        
    Returns:
        Dictionary comparing strategies
    """
    strategies = {
        "baseline": {"use_tta": False, "use_ensemble": False, "use_satclip": False},
        "tta_only": {"use_tta": True, "use_ensemble": False, "use_satclip": False},
        "ensemble_only": {"use_tta": False, "use_ensemble": True, "use_satclip": False},
        "phase1_full": {"use_tta": True, "use_ensemble": True, "use_satclip": True},
    }
    
    results = {}
    
    for name, config in strategies.items():
        print(f"\nEvaluating {name}...")
        pipeline = SatGeoInfer(
            use_tta=config["use_tta"],
            use_ensemble=config["use_ensemble"],
            use_satclip=config["use_satclip"],
        )
        
        start_time = time.time()
        metrics = evaluate_pipeline(
            pipeline,
            dataset,
            sample_size,
            exclude_ids,
            india_only=india_only,
            collect_predictions=collect_predictions,
            seed=seed,
            dedupe_sites=dedupe_sites,
        )
        elapsed = time.time() - start_time
        
        metrics["time_per_sample_ms"] = (elapsed / sample_size) * 1000
        results[name] = metrics
        
        print(f"  Median error: {metrics.get('median_error_km', 'N/A'):.1f} km")
        print(f"  Accuracy@100km: {metrics.get('acc@100km', 0):.2%}")
    
    return results


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Evaluate satellite geolocation accuracy")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate on"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=500,
        help="Number of samples to evaluate"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare different inference strategies"
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Run only baseline (no TTA, no ensemble, no SatCLIP)"
    )
    parser.add_argument(
        "--all-regions",
        action="store_true",
        help="Evaluate full split instead of India subset"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for results"
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Include per-sample predictions in output JSON (useful for calibration)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use streaming mode to avoid full split download"
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="HuggingFace token for gated datasets (or use HF_TOKEN env var)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling evaluation examples",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Evaluate every image even when multiple images come from the same fMoW site",
    )
    
    args = parser.parse_args()
    
    print(f"Loading {args.split} dataset...")
    if importlib.util.find_spec("datasets") is None:
        print("datasets package not installed; evaluation skipped.")
        return
    hf_token = args.hf_token or os.getenv("HF_TOKEN")
    datasets_mod = importlib.import_module("datasets")

    def _try_load_dataset():
        default_cache_dir = str((Path(__file__).parent.parent / "data" / "fmow"))
        kwargs = {
            "path": "danielz01/fMoW",
            "split": args.split,
            "cache_dir": default_cache_dir,
            "streaming": args.streaming,
        }
        if hf_token:
            try:
                return datasets_mod.load_dataset(**kwargs, token=hf_token)
            except TypeError:
                return datasets_mod.load_dataset(**kwargs, use_auth_token=hf_token)
        return datasets_mod.load_dataset(**kwargs)

    try:
        dataset = _try_load_dataset()
    except Exception as exc:
        print("Failed to load danielz01/fMoW.")
        print("If this dataset is gated, provide --hf-token or set HF_TOKEN.")
        print(f"Details: {exc}")
        return
    
    if args.compare:
        results = compare_strategies(
            dataset,
            sample_size=args.sample_size,
            india_only=not args.all_regions,
            collect_predictions=args.save_predictions,
            seed=args.seed,
            dedupe_sites=not args.keep_duplicates,
        )
    elif args.baseline:
        pipeline = SatGeoInfer(use_tta=False, use_ensemble=False, use_satclip=False)
        results = evaluate_pipeline(
            pipeline,
            dataset,
            sample_size=args.sample_size,
            india_only=not args.all_regions,
            collect_predictions=args.save_predictions,
            seed=args.seed,
            dedupe_sites=not args.keep_duplicates,
        )
    else:
        pipeline = SatGeoInfer(use_tta=True, use_ensemble=True)
        results = evaluate_pipeline(
            pipeline,
            dataset,
            sample_size=args.sample_size,
            india_only=not args.all_regions,
            collect_predictions=args.save_predictions,
            seed=args.seed,
            dedupe_sites=not args.keep_duplicates,
        )
    
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(json.dumps(results, indent=2))
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
