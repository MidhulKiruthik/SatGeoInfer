# SatGeoInfer ML Service

Backend service for India-focused satellite geolocation.

## Implemented modules

- `pipeline.py`: orchestrates pre-classification, embedding, retrieval, reranking, clustering, confidence
- `embedder.py`: RemoteCLIP branch with offline-safe fallback
- `satclip_embedder.py`: SatCLIP interface branch (proxy)
- `ensemble.py`: embedding fusion
- `retriever.py`: retrieval backend with local catalog and optional ChromaDB persistence
- `terrain_index.py`: terrain-specific retrieval wrapper
- `reranker.py`: coherence filter + geo-prior + RRF
- `coverage_map.py`: coverage cell mapping and penalty
- `terrain_classifier.py`: lightweight terrain predictor (proxy)
- `confidence.py`, `clustering.py`, `utils.py`: confidence, geo clustering, support utilities

## API endpoints

- `POST /infer`
- `POST /infer/batch`
- `GET /infer/stats`
- `GET /infer/health`
- `GET /coverage`
- `GET /index/stats`
- `POST /index/build` (admin key)
- `GET /health`

## Scripts

- `scripts/build_index.py`
- `scripts/evaluate.py`
- `scripts/coverage_audit.py`
- `scripts/calibrate_confidence.py`
- `scripts/build_terrain_classifier.py`
- `scripts/build_india_classifier.py`
- `scripts/collect_sentinel2.py`
- `scripts/label_terrain.py`
- `scripts/extract_samples.py`
- `scripts/download_fmow.py`

## Run

```bash
pip install -r requirements.txt
python scripts/build_index.py
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## Phase 2 data workflow

```bash
# 1) (Optional) Download fMoW split(s)
python scripts/download_fmow.py --split train --cache-dir ./data/fmow

# 2) Generate Sentinel-2 grid collection + gap-fill plans
python scripts/collect_sentinel2.py --grid-step 0.5 --target-per-cell 10 --min-per-cell 3

# 3) Build / refresh index (global + terrain FAISS)
python scripts/build_index.py --split train --max-samples 1500 --use-tta

# 4) Label terrain (manual overrides + proxy labels)
python scripts/label_terrain.py

# 5) Audit coverage and generate gap-fill task list
python scripts/coverage_audit.py --grid-step 0.5 --min-per-cell 3 --target-per-cell 10
```

## Phase 3 training + calibration workflow

```bash
# 1) Build index with val split available locally
python scripts/build_index.py --split val --max-samples 1000 --all-regions --cache-dir ./data/fmow

# 2) Ensure terrain labels exist, then train linear probes
python scripts/label_terrain.py
python scripts/build_terrain_classifier.py --min-samples 100 --feature-dim 768
python scripts/build_india_classifier.py --min-samples 100 --feature-dim 768

# 3) Evaluate and collect predictions for calibration
python scripts/evaluate.py --split val --sample-size 500 --all-regions --save-predictions --output data/eval_precal.json

# 4) Fit isotonic confidence calibrator and re-evaluate
python scripts/calibrate_confidence.py --eval-json data/eval_precal.json --threshold-km 50
python scripts/evaluate.py --split val --sample-size 500 --all-regions --save-predictions --output data/eval_postcal.json
```

The evaluation JSON now includes:
- core metrics (`mean_error_km`, `median_error_km`, `acc@K`)
- `terrain_metrics` and `region_metrics`
- calibration metrics (`ece_50km`, `ece_100km`, Brier scores)
