"""Coverage endpoint for index heatmap and catalog stats."""

from fastapi import APIRouter

router = APIRouter(tags=["coverage"])


@router.get("/coverage")
async def get_coverage():
    from satgeoinfer import create_retriever

    retriever = create_retriever()
    coverage = retriever.get_coverage_map()
    sparse_cells = sum(1 for _, n in coverage.items() if n < 3)
    return {
        "total_images": retriever.get_collection_size(),
        "total_cells": len(coverage),
        "sparse_cells": sparse_cells,
        "coverage_map": coverage,
    }
