"""Coverage map helpers and sparse-cell penalties."""

from dataclasses import dataclass


def latlon_to_grid_cell(lat: float, lon: float, step: float = 0.5) -> str:
    lat_bucket = round(lat / step) * step
    lon_bucket = round(lon / step) * step
    return f"lat_{lat_bucket:.1f}_lon_{lon_bucket:.1f}"


@dataclass
class CoverageInfo:
    cell: str
    n_images: int
    penalty: float
    warning: bool


class CoverageMap:
    def __init__(self, coverage_map: dict[str, int] | None = None):
        self.coverage_map = coverage_map or {}

    def get_penalty(self, lat: float, lon: float) -> CoverageInfo:
        cell = latlon_to_grid_cell(lat, lon)
        n_images = int(self.coverage_map.get(cell, 0))
        if n_images == 0:
            penalty = 0.50
        elif n_images < 3:
            penalty = 0.25
        elif n_images < 10:
            penalty = 0.10
        else:
            penalty = 0.0
        return CoverageInfo(cell=cell, n_images=n_images, penalty=penalty, warning=penalty >= 0.25)


def create_coverage_map(coverage: dict[str, int]) -> CoverageMap:
    return CoverageMap(coverage)
