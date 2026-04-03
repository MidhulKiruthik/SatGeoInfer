# SatGeoInfer

SatGeoInfer is an India-focused satellite image geolocation system built around retrieval-based inference. Given an RGB satellite image, the system estimates a likely latitude/longitude region by embedding the image, searching a geotagged reference index, reranking candidates, clustering retrieved coordinates, and returning a location prediction with confidence metadata.

This repository contains the source code, backend service, frontend interface, evaluation scripts, and paper manuscript used for the project.

## Reduced Project Scope

This submission version focuses on a practical and reproducible prototype rather than the full long-term architecture described in [Final-arch.md](./Final-arch.md).

The current scoped implementation covers:

- India-focused satellite image inference pipeline
- RemoteCLIP-centered image embedding
- FAISS-based retrieval over a curated geotagged index
- Terrain-aware routing and reranking
- Geographic clustering for final coordinate estimation
- Confidence estimation and optional calibration
- FastAPI backend for inference and index statistics
- React frontend for image upload and result visualization

The broader future architecture in `Final-arch.md` includes additional components such as larger-scale data expansion, stronger geographic priors, real multi-branch embedding ensembles, and richer deployment features.

## Repository Structure

```text
satellite-image-retrieval/
|-- frontend/                  # React frontend
|-- ml-service/                # FastAPI backend + ML pipeline
|   |-- app/                   # API routes
|   |-- satgeoinfer/           # Core retrieval and inference modules
|   |-- scripts/               # Indexing, evaluation, calibration, utilities
|   |-- data/                  # Built artifacts and evaluation outputs
|   `-- requirements.txt
|-- Final-arch.md              # Extended architecture vision
|-- SatGeoInfer_Paper.tex      # Paper manuscript source
|-- SatGeoInfer_Paper.pdf      # Compiled manuscript PDF
|-- docker-compose.yml
`-- README_SUBMISSION.md
```

## Main Components

### Backend

The backend is implemented with FastAPI and exposes endpoints for:

- single-image inference
- batch inference
- coverage statistics
- index statistics
- health checks

Key files:

- [app/main.py](./ml-service/app/main.py)
- [app/routes/infer.py](./ml-service/app/routes/infer.py)
- [app/routes/coverage.py](./ml-service/app/routes/coverage.py)

### ML Pipeline

The inference pipeline includes:

1. image embedding
2. optional India gating / terrain prediction
3. FAISS retrieval from indexed reference images
4. reranking using lightweight scene and geographic signals
5. agglomerative clustering of candidate coordinates
6. confidence estimation and reporting

Key files:

- [satgeoinfer/pipeline.py](./ml-service/satgeoinfer/pipeline.py)
- [satgeoinfer/embedder.py](./ml-service/satgeoinfer/embedder.py)
- [satgeoinfer/retriever.py](./ml-service/satgeoinfer/retriever.py)
- [satgeoinfer/reranker.py](./ml-service/satgeoinfer/reranker.py)
- [satgeoinfer/clustering.py](./ml-service/satgeoinfer/clustering.py)
- [satgeoinfer/confidence.py](./ml-service/satgeoinfer/confidence.py)

### Frontend

The frontend provides:

- image upload
- inference request handling
- result display
- globe and coverage visualization components

Key files:

- [frontend/src/App.tsx](./frontend/src/App.tsx)
- [frontend/src/components/ImageUpload.tsx](./frontend/src/components/ImageUpload.tsx)
- [frontend/src/components/Globe.tsx](./frontend/src/components/Globe.tsx)
- [frontend/src/components/CoverageMap.tsx](./frontend/src/components/CoverageMap.tsx)

## Setup Instructions

### Prerequisites

- Python 3.10+
- Node.js 18+
- `pip`
- `npm`

### 1. Clone the Repository

```bash
git clone <your-github-repo-link>
cd satellite-image-retrieval
```

### 2. Set Up the Backend

```bash
cd ml-service
pip install -r requirements.txt
```

### 3. Build or Refresh the Retrieval Index

```bash
python scripts/build_index.py
```

This generates local indexing artifacts and metadata used by the inference pipeline.

### 4. Run the Backend API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at:

- `http://localhost:8000`
- interactive docs: `http://localhost:8000/docs`

### 5. Run the Frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The frontend will usually run at:

- `http://localhost:5173`

## Evaluation Workflow

Example evaluation commands:

```bash
cd ml-service
python scripts/evaluate.py --split val --output data/eval_results.json
```

Optional utility scripts:

```bash
python scripts/build_terrain_classifier.py
python scripts/build_india_classifier.py
python scripts/calibrate_confidence.py --eval-json data/eval_results.json
python scripts/coverage_audit.py
```

## Expected Outputs

The project can produce:

- index build reports
- evaluation JSON files
- confidence calibration artifacts
- coverage maps
- paper manuscript PDF

Common artifact locations:

- [ml-service/data/](./ml-service/data/)
- [SatGeoInfer_Paper.tex](./SatGeoInfer_Paper.tex)
- [SatGeoInfer_Paper.pdf](./SatGeoInfer_Paper.pdf)

## Results Summary

Replace this section with your final verified values before submission.

Suggested format:

```text
Dataset used:
Index size:
Evaluation split:
Median error (km):
Accuracy@100 km:
Accuracy@200 km:
Accuracy@500 km:
```

If you want a cautious wording style for the report, use:

> The current prototype demonstrates end-to-end retrieval-based satellite geolocation on an India-focused subset and provides a reproducible baseline for future refinement.

## Current Limitations

- The current submission version is a reduced-scope prototype, not the full final architecture.
- Performance depends strongly on the size and quality of the indexed dataset.
- Some advanced components described in `Final-arch.md` remain future work.
- Large-scale India-wide generalization is not yet fully validated.

## Manuscript and Supporting Material

This repository includes the project manuscript source and compiled PDF:

- [SatGeoInfer_Paper.tex](./SatGeoInfer_Paper.tex)
- [SatGeoInfer_Paper.pdf](./SatGeoInfer_Paper.pdf)

For academic or project submission, include:

- repository link
- this README
- manuscript PDF
- evaluation outputs from `ml-service/data/`

## License

See [LICENSE](./LICENSE).
