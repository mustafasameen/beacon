"""Spatial operations with the coordinate-system discipline made explicit."""

from beacon.spatial.crs import (
    GEOGRAPHIC_EPSG,
    describe_crs,
    ensure_metric,
    ensure_shared_crs,
    is_geographic,
)
from beacon.spatial.zonal import STATISTICS, recorded_zonal_stats, zonal_stats

__all__ = [
    "GEOGRAPHIC_EPSG",
    "STATISTICS",
    "describe_crs",
    "ensure_metric",
    "ensure_shared_crs",
    "is_geographic",
    "recorded_zonal_stats",
    "zonal_stats",
]
