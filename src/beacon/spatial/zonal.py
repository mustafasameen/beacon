"""Reduce a raster hazard or exposure surface onto vector analysis units.

A hazard surface -- an elevation model, a flood-depth grid, anything sampled on a regular pixel
grid -- has to be turned into one number per polygon before it can rank census tracts against
each other, and that reduction is not a formality. Which statistic does the reducing is itself a
choice with consequences for the ranking it produces: :func:`zonal_stats`'s docstring explains
why, and :func:`recorded_zonal_stats` exists so that choice is written to the manifest rather than
made silently, the same way every other consequential default in this package is.

``mean``, ``min`` and ``max`` are computed by
`rasterstats <https://github.com/perrygeo/python-rasterstats>`_. ``share_above`` is not --
rasterstats has no threshold/share-of-pixels statistic -- so it keeps the hand-rolled per-polygon
pixel extraction the other three used to share with it; see :func:`_share_above_one`.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import rasterstats
from rasterio.io import DatasetReader, MemoryFile
from rasterio.mask import mask as rio_mask
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from beacon.errors import CRSError
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.spatial.crs import ensure_shared_crs

#: Every statistic :func:`zonal_stats` can compute. Also the source of truth
#: :func:`recorded_zonal_stats` uses to build the "alternatives not taken" list for the
#: :class:`~beacon.manifest.Choice` it records, and what :func:`zonal_stats` itself validates
#: ``statistic`` against.
STATISTICS: tuple[str, ...] = ("mean", "min", "max", "share_above")


def zonal_stats(
    polygons: gpd.GeoDataFrame,
    raster_bytes: bytes,
    *,
    statistic: str = "mean",
    id_field: str | None = None,
    threshold: float | None = None,
    all_touched: bool = False,
) -> dict[str, float]:
    """Reduce a single-band raster onto each polygon in ``polygons``, one number per feature.

    Why the statistic is a choice, not a detail
    --------------------------------------------
    Which reduction to use is not interchangeable bookkeeping; it changes which tracts come out
    on top. Consider a flood-depth raster over two tracts: a small tract sitting entirely in a
    0.9 m deep pocket, and a large tract that is mostly dry but has a 2 m deep channel running
    through one corner of it. The **mean** ranks the first tract as more exposed, since 0.9 m
    beats a large-tract average pulled down by its dry majority. The **max** ranks the second
    tract as far more exposed, since 2 m beats 0.9 m everywhere. **share_above** a
    policy-relevant depth, say 0.3 m, can rank either tract highest depending on how much of each
    one's area that channel actually covers. None of these statistics is wrong; they answer
    different questions ("typical exposure", "worst-case exposure", "how much of the tract is
    affected") that produce different priority orderings from the same underlying raster. That
    difference in ordering is the quantity the sensitivity stage measures: how far a run's
    priority set moves when a technical choice like this one is varied instead of held fixed.
    A zonal-statistics function that hard-coded one statistic without surfacing it as
    a choice would make that measurement impossible, because there would be nothing recorded to
    vary it against. See :func:`recorded_zonal_stats` for the wrapper that records it.

    Parameters
    ----------
    polygons:
        A GeoDataFrame of analysis units, for example census tracts. Must declare a CRS; see
        "CRS handling" below.
    raster_bytes:
        The raw bytes of a single-band raster that GDAL can open, a GeoTIFF in practice: this is
        what :class:`beacon.sources.usgs_elevation.RasterElevation` returns. Must have an
        embedded CRS.
    statistic:
        One of :data:`STATISTICS`: ``"mean"``, ``"min"``, ``"max"``, or ``"share_above"``.
        ``"share_above"`` additionally requires ``threshold``.
    id_field:
        Column of ``polygons`` to key the result dictionary by, read as ``str(value)``. Defaults
        to the GeoDataFrame's own index.
    threshold:
        Required when ``statistic="share_above"``. Pixels strictly greater than this value count
        toward the share; there is no default because there is no elevation or depth that is a
        sensible cutoff for every use of this function.
    all_touched:
        Passed through to ``rasterio.mask.mask``. ``False`` (the default) counts a pixel only
        when its center falls inside the polygon, the conventional definition for area
        statistics. ``True`` counts any pixel the polygon geometry touches at all, which
        over-counts area for a small or thin polygon but can return a pixel for a polygon smaller
        than one pixel, where ``False`` would return none.

    CRS handling
    ------------
    The raster and the polygons are, in the ordinary case, in different coordinate systems: 3DEP
    exports in EPSG:3857 (see :class:`~beacon.sources.usgs_elevation.RasterElevation`), while
    census tract polygons commonly arrive in EPSG:4326. That mismatch is the normal case, not an
    error condition, and is handled by reprojecting the polygons onto the raster's CRS through
    :func:`beacon.spatial.crs.ensure_shared_crs`. The vector side is reprojected, not the raster
    side, because resampling a raster onto a new pixel grid is lossy and comparatively expensive,
    while reprojecting a polygon's vertices is exact and cheap; this mirrors how every zonal
    statistics tool in common use treats the same asymmetry. Reprojection happens whenever the
    two CRSs are not identical; nothing here tries to guess "close enough" and skip it. If either
    the raster or the polygons declares no CRS at all, this raises
    :class:`~beacon.errors.CRSError` rather than assuming one, because a wrong guess here would
    silently misalign every geometry against the pixel grid and the resulting numbers would still
    look entirely plausible.

    Nodata and off-raster polygons
    -------------------------------
    Pixels equal to the raster's declared nodata value are excluded from every statistic; they
    are never averaged, minimized, maximized, or counted toward ``share_above``. A polygon with
    no overlapping *valid* pixels, whether because it falls entirely outside the raster's extent
    or because every pixel it does overlap is nodata, returns ``float("nan")`` for that polygon,
    never ``0.0``. Zero is a real elevation (sea level) and a real flood depth (no flooding), so a
    silent ``0.0`` standing in for "no data here" would be indistinguishable from an actual
    measurement of zero; ``nan`` is not, and downstream code can and should check for it.
    """
    if statistic not in STATISTICS:
        raise ValueError(
            f"zonal_stats: unknown statistic {statistic!r}; choose one of {sorted(STATISTICS)}"
        )
    if statistic == "share_above" and threshold is None:
        raise ValueError(
            "zonal_stats: statistic='share_above' requires a 'threshold' to compare pixels "
            "against; there is no default depth or elevation that is sensible for every use of "
            "this function."
        )

    with MemoryFile(raster_bytes) as memfile, memfile.open() as dataset:
        if dataset.crs is None:
            raise CRSError(
                "zonal_stats: the raster declares no CRS. A GeoTIFF with no embedded spatial "
                "reference cannot be aligned to the polygons, and assuming one (for example the "
                "EPSG:3857 that the 3DEP service usually exports) risks silently misplacing "
                "every pixel if this particular raster is not what it usually is."
            )

        raster_crs = dataset.crs
        raster_footprint = gpd.GeoDataFrame(geometry=[box(*dataset.bounds)], crs=raster_crs)
        aligned_polygons, _ = ensure_shared_crs(polygons, raster_footprint, target=raster_crs)

        nodata = dataset.nodata
        keys = (
            aligned_polygons[id_field].astype(str)
            if id_field is not None
            else aligned_polygons.index.astype(str)
        )
        geometries = list(aligned_polygons.geometry)

        if statistic == "share_above":
            values = [
                _share_above_one(dataset, geometry, nodata, threshold, all_touched)
                for geometry in geometries
            ]
            return dict(zip(keys, values))

        # A geometry rasterstats cannot parse at all (None, or shapely-empty) is resolved to nan
        # here rather than handed to it: rasterstats raises ValueError on those, rather than the
        # one-nan-per-feature it returns for a well-formed geometry that simply has no overlap.
        live_positions = [
            i
            for i, geometry in enumerate(geometries)
            if geometry is not None and not geometry.is_empty
        ]
        values = [float("nan")] * len(geometries)
        if live_positions:
            # float64, matching the explicit cast _share_above_one still makes below: rasterstats
            # accumulates ``mean`` in the input array's own dtype, and the source raster is
            # commonly float32, which is precise enough for any single elevation or depth value
            # but not guaranteed to be for a mean summed over many pixels.
            computed = rasterstats.zonal_stats(
                vectors=[geometries[i] for i in live_positions],
                raster=dataset.read(1).astype("float64"),
                affine=dataset.transform,
                nodata=nodata,
                stats=[statistic],
                all_touched=all_touched,
            )
            for position, row in zip(live_positions, computed):
                value = row[statistic]
                values[position] = float("nan") if value is None else float(value)

    return dict(zip(keys, values))


def _share_above_one(
    dataset: DatasetReader,
    geometry: BaseGeometry | None,
    nodata: float | None,
    threshold: float,
    all_touched: bool,
) -> float:
    """Extract one polygon's valid pixels and return the share strictly above ``threshold``.

    The one statistic rasterstats does not compute (see the module docstring), so this keeps the
    hand-rolled per-polygon extraction ``mean``/``min``/``max`` used before they moved to it.
    ``rasterio.mask.mask`` raises ``ValueError`` when a geometry's bounding box does not overlap
    the raster at all; that is caught here and turned into ``nan`` instead of being left to
    propagate, because "this tract is outside the raster's coverage" is an expected outcome for a
    hazard layer that does not cover a whole county, not a bug to crash the whole reduction over.
    A geometry whose bounding box overlaps the raster but whose actual shape covers no pixel
    center, a sliver at the very edge of the raster's extent for instance, does not raise at all;
    it comes back as an all-masked array, which the ``not np.any(valid)`` check below catches the
    same way, producing the same ``nan``.
    """
    if geometry is None or geometry.is_empty:
        return float("nan")

    try:
        masked, _ = rio_mask(
            dataset, [geometry], crop=True, filled=False, all_touched=all_touched
        )
    except ValueError:
        return float("nan")

    band = masked[0]
    valid = ~np.ma.getmaskarray(band)
    if nodata is not None:
        valid &= band.data != nodata
    if not np.any(valid):
        return float("nan")

    values = band.data[valid].astype("float64")
    return float(np.mean(values > threshold))


def recorded_zonal_stats(
    polygons: gpd.GeoDataFrame,
    raster_bytes: bytes,
    manifest: Manifest,
    *,
    stage: str,
    statistic: str = "mean",
    alternatives: list[str] | None = None,
    id_field: str | None = None,
    threshold: float | None = None,
    all_touched: bool = False,
    rationale: str | None = None,
) -> dict[str, float]:
    """Run :func:`zonal_stats` and record which statistic was used as a manifest ``Choice``.

    ``zonal_stats``'s own docstring explains why the statistic materially changes which tracts
    rank highest; this wrapper is what keeps that choice from being made silently. It is recorded
    with ``kind=ChoiceKind.TECHNICAL``, expert-contestable and measurable rather than a matter of
    values, which is the same category ``manifest.py``'s own docstring gives as its worked
    example: "which join predicate relates a raster hazard surface to tract polygons." It is
    recorded with ``settled_by=Settlement.DEFAULT`` because nothing upstream of this function has
    put the choice to a person or settled it by measurement; a caller that has done either should
    record its own ``Choice`` with the matching ``settled_by`` instead of relying on this one.

    ``alternatives`` defaults to every entry in :data:`STATISTICS` other than the one taken.
    ``Choice.__post_init__`` raises if ``alternatives`` is empty, specifically so a choice cannot
    be recorded in a way that leaves the sensitivity stage nothing to vary; passing the full set
    of untaken options, not just one of them, is what makes this choice actually re-runnable
    later under ``min``, ``max``, and ``share_above`` in turn rather than only one alternative.
    """
    if alternatives is None:
        alternatives = [s for s in STATISTICS if s != statistic]

    if rationale is None:
        rationale = (
            f"statistic={statistic!r} was used to reduce the raster onto each polygon without "
            "evidence favoring it over the alternatives; mean, max and share_above can rank the "
            "same tracts differently (see zonal_stats's docstring), so this default is recorded "
            "to be varied by the sensitivity stage rather than treated as settled."
        )

    manifest.record_choice(
        Choice(
            stage=stage,
            name="zonal_statistic",
            taken=statistic,
            alternatives=alternatives,
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.DEFAULT,
            rationale=rationale,
        )
    )

    return zonal_stats(
        polygons,
        raster_bytes,
        statistic=statistic,
        id_field=id_field,
        threshold=threshold,
        all_touched=all_touched,
    )
