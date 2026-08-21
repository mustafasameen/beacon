"""Stage 5 · STATE -- Build the typed layer store the analysis stage reads from.

Static by construction. The layers are built once; a live parameter change re-runs the analysis
against the same store rather than rebuilding it. Time enters as a scenario parameter, such as an
amount of warning available, not as a stream.

This stage is small and mostly a checkpoint, and its only real job is refusing to pass on a
store that is internally inconsistent: it checks that exactly one layer claims to define the
analysis units, that every layer's data actually carries the CRS the layer itself declares, that
every layer covers the same tracts the units frame does, and that the unit count matches what
ALIGN's own acquisition reported. None of these are things ALIGN could not have gotten wrong
without anything downstream noticing -- a mismatch here would otherwise surface, if at all, as a
subtly wrong number several stages later with no indication of where it came from.
"""

from __future__ import annotations

from typing import Any

from beacon.errors import CRSError
from beacon.manifest import Manifest
from beacon.stages.contracts import Layer, State

STAGE = "s05_state"


def run(layers: dict[str, Layer], manifest: Manifest) -> State:
    """Assemble ``layers`` into a :class:`~beacon.stages.contracts.State`, or raise.

    Raises rather than returning a best-effort store, matching the fail-closed convention the
    rest of this package follows (see ``beacon.manifest``'s own module docstring): a store built
    from layers that disagree with each other about their own CRS, their own row count, or how
    many units actually exist would look exactly like a good one to any stage that trusts it.
    """
    boundary = _find_boundary_layer(layers)
    units = boundary.data

    for layer in layers.values():
        _validate_layer_crs(layer)

    epsg = _validate_shared_vector_epsg(layers, boundary)

    for layer in layers.values():
        if layer.kind == "vector" and layer is not boundary:
            _validate_row_count(layer, units)

    _validate_unit_count(units, boundary.source, manifest)

    units = _merge_onto_units(units, layers, boundary, manifest)

    return State(layers=layers, units=units, epsg=epsg)


#: Columns every per-tract layer carries for joining and drawing rather than for analysis.
_STRUCTURAL_COLUMNS = frozenset({"GEOID", "geometry"})


def _merge_onto_units(units: Any, layers: dict[str, Layer], boundary: Layer, manifest: Manifest):
    """Fold each layer's derived values onto the analysis units, keyed on ``GEOID``.

    The alignment stage returns one layer per source, each already reduced to one row per
    tract. Analysis reads a single frame, because a scoring formula that reached into several
    layers would have to re-derive the join every time it needed a value, and every one of
    those joins is a chance to line the rows up wrongly.

    Merged on ``GEOID`` rather than on row order. The layers are built in the same order today,
    so a positional concatenation would work and would keep working right up until one source
    is fetched with paging or a filter that reorders it, at which point every tract would carry
    another tract's numbers and nothing would raise.

    A column appearing in two layers is an error rather than something to silently keep one of.
    """
    merged = units.copy()
    seen: dict[str, str] = {}
    for name, layer in layers.items():
        if layer is boundary or layer.kind != "vector":
            continue
        frame = layer.data
        if "GEOID" not in frame.columns:
            raise ValueError(
                f"s05_state: layer {name!r} has no GEOID column, so its values cannot be "
                "attributed to a tract. Every per-tract layer must carry the join key."
            )
        values = [c for c in frame.columns if c not in _STRUCTURAL_COLUMNS]
        for col in values:
            if col in seen:
                raise ValueError(
                    f"s05_state: column {col!r} is produced by both layer {seen[col]!r} and "
                    f"layer {name!r}. Silently keeping one would make the analysis depend on "
                    "layer ordering."
                )
            seen[col] = name
        merged = merged.merge(frame[["GEOID", *values]], on="GEOID", how="left", validate="1:1")

    if len(merged) != len(units):
        raise ValueError(
            f"s05_state: merging layers changed the unit count from {len(units)} to "
            f"{len(merged)}, which means a join key was not unique."
        )
    manifest.note(
        f"state: {len(seen)} derived column(s) merged onto {len(merged)} units from "
        f"{len({v for v in seen.values()})} layer(s)"
    )
    return merged


def _find_boundary_layer(layers: dict[str, Layer]) -> Layer:
    """Return the single layer with ``role == "boundary"``, or raise.

    Deliberately keyed on ``role`` rather than on a fixed dict key such as ``"tracts"``: the
    dict keys ALIGN happens to use are not part of the contract in ``contracts.py`` (only the
    ``Layer``/``State`` types are), so STATE must not assume it knows them.
    """
    boundary_layers = [layer for layer in layers.values() if layer.role == "boundary"]
    if len(boundary_layers) != 1:
        raise ValueError(
            f"{STAGE}: expected exactly one layer with role='boundary' to serve as the "
            f"analysis units, found {len(boundary_layers)}"
        )
    return boundary_layers[0]


def _validate_layer_crs(layer: Layer) -> None:
    """Check that ``layer.data`` is actually in the CRS ``layer.epsg`` claims it is.

    A vector layer's ``epsg`` must match its GeoDataFrame's own ``crs`` exactly: if ALIGN
    reprojected the data without updating the field, or never set a CRS at all, every later
    stage that trusts ``Layer.epsg`` instead of re-checking the data would be silently misled.

    A raster layer is deliberately not required to match the *store-wide* analysis CRS the way
    a vector layer is. ``beacon.spatial.zonal.zonal_stats`` reprojects the *vector* side of a
    raster/vector combination onto the raster's own CRS rather than resampling the raster,
    because resampling pixels is lossy while reprojecting polygon vertices is exact (see that
    module's own CRS-handling docs). A raster layer's ``epsg`` therefore documents its own
    native CRS, and is checked here only for self-consistency -- that its bytes actually match
    what it claims -- never for agreement with the vector layers around it.
    """
    if layer.kind == "vector":
        crs = getattr(layer.data, "crs", None)
        if crs is None:
            raise CRSError(
                f"{STAGE}: layer {layer.name!r} declares epsg={layer.epsg} but its GeoDataFrame "
                "carries no CRS at all; a store built from an unlabelled frame cannot be "
                "trusted to be in the CRS it claims"
            )
        if crs.to_epsg() != layer.epsg:
            raise CRSError(
                f"{STAGE}: layer {layer.name!r} declares epsg={layer.epsg} but its data is "
                f"actually in EPSG:{crs.to_epsg()}"
            )
    elif layer.kind == "raster":
        _validate_raster_layer_crs(layer)


def _validate_raster_layer_crs(layer: Layer) -> None:
    data: Any = layer.data
    if isinstance(data, (bytes, bytearray)):
        import rasterio

        with rasterio.io.MemoryFile(bytes(data)) as memfile, memfile.open() as dataset:
            crs = dataset.crs
    else:
        crs = getattr(data, "crs", None)

    if crs is None:
        raise CRSError(
            f"{STAGE}: raster layer {layer.name!r} declares epsg={layer.epsg} but carries no "
            "embedded CRS"
        )
    if crs.to_epsg() != layer.epsg:
        raise CRSError(
            f"{STAGE}: raster layer {layer.name!r} declares epsg={layer.epsg} but its data is "
            f"actually in EPSG:{crs.to_epsg()}"
        )


def _validate_shared_vector_epsg(layers: dict[str, Layer], boundary: Layer) -> int | None:
    """Check every vector layer agrees on one analysis CRS, and return it.

    Raster layers are excluded from this agreement by design; see
    :func:`_validate_layer_crs`.
    """
    vector_epsgs = {layer.epsg for layer in layers.values() if layer.kind == "vector"}
    if len(vector_epsgs) > 1:
        raise CRSError(
            f"{STAGE}: vector layers disagree on their analysis CRS ({sorted(vector_epsgs)}); "
            "every vector layer must have been brought into the same CRS by ALIGN before STATE "
            "can treat them as one consistent store"
        )
    return boundary.epsg


def _validate_row_count(layer: Layer, units: Any) -> None:
    """Every non-boundary vector layer must carry exactly one row per analysis unit.

    ALIGN is expected to reduce and reindex every layer onto the full set of tracts, including
    tracts a layer's own source failed to cover (as NaN, not as a missing row; see
    ``s04_align._join_tract_table``). A row count that does not match ``units`` means a layer
    reached this stage without actually being reduced onto the analysis units at all.
    """
    if len(layer.data) != len(units):
        raise ValueError(
            f"{STAGE}: layer {layer.name!r} has {len(layer.data)} row(s) but the analysis units "
            f"frame has {len(units)}; every layer must be aligned one row per unit"
        )


def _validate_unit_count(units: Any, boundary_source: str, manifest: Manifest) -> None:
    """Check that the number of analysis units matches what acquisition reported fetching.

    A paged fetch (``ArcGISFeatureSource.fetch_all``) records one
    :class:`~beacon.manifest.Fetch` per page, each with its own ``n_records``, so "what
    acquisition reported" is the sum across every successful page for the boundary layer's
    source, not any single page's count. When no matching fetch is found on the manifest at all
    -- an offline test that builds a ``State`` directly from synthetic layers, for instance --
    there is nothing recorded to check the unit count against, so this passes rather than
    raising: the absence of a fetch record is not evidence of a mismatch.
    """
    reported = sum(
        fetch.n_records or 0
        for fetch in manifest.fetches
        if fetch.source == boundary_source and fetch.ok
    )
    if reported and reported != len(units):
        raise ValueError(
            f"{STAGE}: acquisition reported {reported} record(s) for {boundary_source!r} "
            f"(summed across every successful page on the manifest) but the analysis units "
            f"frame has {len(units)} row(s); STATE refuses to pass on a unit frame whose size "
            "does not match what was actually fetched"
        )
