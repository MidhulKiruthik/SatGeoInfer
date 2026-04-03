# SatGeoInfer

SatGeoInfer is an India-focused satellite image geolocation project built around retrieval-based inference over geotagged reference imagery. The system takes an RGB satellite image, embeds it, retrieves similar indexed scenes, reranks candidates, clusters their coordinates, and returns a predicted location with confidence metadata.

This repository contains the source code, backend service, frontend interface, evaluation scripts, and manuscript materials for the project.

## Current Scope

This repository reflects a reduced and practical project scope derived from the broader design in [Final-arch.md](./Final-arch.md).

Implemented in the current codebase:

- FastAPI backend for inference and index inspection
- React frontend for upload and result visualization
- RemoteCLIP-centered embedding pipeline
- FAISS-based retrieval over an India-focused reference index
- terrain-aware routing and reranking
- agglomerative clustering for coordinate estimation
- confidence scoring and optional calibration
- evaluation scripts and manuscript assets

The long-term architecture in `Final-arch.md` remains a roadmap for future expansion rather than a claim that every component is already complete.

## Repository Structure

```text
satellite-image-retrieval/
|-- frontend/
|-- ml-service/
|   |-- app/
|   |-- satgeoinfer/
|   |-- scripts/
|   `-- data/
|-- Final-arch.md
|-- SatGeoInfer_Paper.tex
|-- SatGeoInfer_Paper.pdf
|-- README.md
`-- README_SUBMISSION.md
```

## Setup

### Backend

```bash
cd ml-service
pip install -r requirements.txt
python scripts/build_index.py
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Backend URLs:

- `http://localhost:8000`
- `http://localhost:8000/docs`

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend URL:

- `http://localhost:5173`

## Useful Scripts

```bash
cd ml-service
python scripts/build_index.py
python scripts/evaluate.py --split val --output data/eval_results.json
python scripts/build_terrain_classifier.py
python scripts/build_india_classifier.py
python scripts/calibrate_confidence.py --eval-json data/eval_results.json
python scripts/coverage_audit.py
```

## Main Files

- [Final-arch.md](./Final-arch.md): extended architecture and future roadmap
- [README_SUBMISSION.md](./README_SUBMISSION.md): submission-oriented repository note
- [SatGeoInfer_Paper.tex](./SatGeoInfer_Paper.tex): manuscript source
- [SatGeoInfer_Paper.pdf](./SatGeoInfer_Paper.pdf): compiled manuscript

## Notes

- Large local caches, downloaded datasets, checkpoints, and generated indexes are intentionally excluded from git.
- The repository is meant to contain complete implementation code and supporting manuscript files, not heavyweight local training/runtime artifacts.

## License

See [LICENSE](./LICENSE).
