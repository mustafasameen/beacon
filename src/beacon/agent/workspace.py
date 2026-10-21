"""The filesystem the agent's generated code actually works in.

Generated analysis code does not receive data through tool arguments. Passing a
1,115-row layer into a tool call and back out again would put the whole dataset through the
model's context twice, and there is no version of that which scales to a raster. Instead every
fetched layer is written into the sandbox's working directory as a file, and the code the model
writes opens those files the way an analyst would.

This module owns that directory's contents: what is staged into it, the small helper module the
generated code imports to find things, and what is read back out afterwards. It deliberately does
not own the sandbox itself -- :class:`beacon.sandbox.ExecutionSandbox` does, including every
limit and guard -- so that the question "what can generated code reach" has exactly one answer,
in one place, and this module cannot quietly widen it.

The helper module written into the workspace is plain Python with no beacon import. Generated
code runs inside the sandbox, where ``beacon`` is not importable and should not be: a program
that could import this package could call the network layer directly and skip every guard the
sandbox exists to apply.

Design lineage: Realises designed stage 5 (Shared Disaster State): the layer store the analysis
reads from, here as files rather than an in-memory knowledge graph.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

#: Written into the workspace as ``beacon_ws.py`` for generated code to import. Kept small and
#: dependency-free on purpose: every symbol here is one the model has to be told about in a tool
#: description, and an API the model has to guess at is an API it will guess wrong.
_HELPER = '''\
"""Find the layers this run staged, and hand results back. Import this; do not read paths."""

import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_INDEX = os.path.join(_HERE, "layers.json")


def layers():
    """Every staged layer: name -> {path, format, rows, fields, epsg, role, source}."""
    with open(_INDEX) as handle:
        return json.load(handle)


def path(name):
    """The absolute path of one staged layer, or raise KeyError naming what is available."""
    index = layers()
    if name not in index:
        raise KeyError(
            "no layer named %r. Staged layers are: %s" % (name, ", ".join(sorted(index)))
        )
    recorded = index[name]["path"]
    return recorded if os.path.isabs(recorded) else os.path.join(_HERE, recorded)


def load(name):
    """Open one staged layer, or the saved result.

    ``load("result")`` is the call the follow-up instructions name, and the result is not a
    staged layer -- it is written beside them as result.csv -- so it is answered here rather
    than raising a KeyError that lists every layer except the one asked for.
    """
    import geopandas
    import pandas

    entry = layers()[name] if name in layers() else None
    if entry is None:
        if name == "result":
            return load_result()
        return load_or_raise(name)
    if entry["format"] == "parquet":
        return pandas.read_parquet(path(name))
    return geopandas.read_parquet(path(name))


def load_or_raise(name):
    path(name)  # raises with the available names
    raise KeyError(name)


def load_result():
    """The result already saved by this workspace: one row per unit, with its score.

    The name an agent reaches for unprompted. It existed as a guess before it existed as a
    function: a follow-up asked why one hospital ranked where it did, called this, got a bare
    AttributeError, tried twice more and then told the planner it was "encountering a technical
    issue with code execution".

    **It reads the file, rather than delegating to load().** Delegating is what it did first,
    and load() resolves names through the staged-layer index, which the result is not in -- so
    the function written to answer the obvious guess raised a KeyError listing every layer
    except the one asked for. The same exchange, one error type further on.
    """
    import os

    import pandas

    saved = os.path.join(_HERE, "result.csv")
    if not os.path.exists(saved):
        raise FileNotFoundError(
            "no result has been saved yet. save_result(...) writes it; until then there is "
            "nothing to load. Staged layers are: %s" % ", ".join(sorted(layers()))
        )
    return pandas.read_csv(saved)


def __getattr__(name):
    """Anything else, answered with what this module does have.

    Python's own message for a missing module attribute names only what was asked for, so a
    wrong guess reads to the agent as a broken sandbox rather than a wrong call, and it retries
    the same thing instead of correcting it.
    """
    offered = "choice, layers, load, load_result, load_or_raise, path, save_result"
    raise AttributeError(
        "beacon_ws has no %r. It offers: %s. The saved ranking is load_result(); "
        "staged layers are layers(), and load(name) opens one." % (name, offered)
    )


def choice(name, default=None):
    """The current value of one discretionary choice.

    Read every value a reasonable analyst could have set differently through this, rather than
    writing it as a literal. The pipeline re-executes this same code afterwards with different
    values here to find out how much each choice actually moved the ranking; a value written as
    a literal cannot be varied, so it silently drops out of that analysis and is reported as
    having no effect.

    Compare the returned value for equality, never by searching for a word inside it. Options are
    written for a person to read, so one option's prose routinely contains another's keyword:
    "annual frequency" and "expected annual dollar loss, which combines hazard frequency,
    exposure and vulnerability" both contain "frequency", and a branch on
    ``if "frequency" in value.lower()`` sends both down the same path. The unreachable arm then
    reports an effect of zero -- one run hid a difference of 6 places in its top 20 that way.
    """
    with open(os.path.join(_HERE, "choices.json")) as handle:
        current = json.load(handle)
    return current.get(name, default)


def differs_beyond_margin(a, moe_a, b, moe_b):
    """Whether two survey estimates are far enough apart to be told apart.

    American Community Survey estimates are published with a margin of error, and at census-tract
    level those margins are often large relative to the difference between two tracts. Ranking on
    the point estimates alone treats a gap of 40 people between two tracts as real when both
    carry margins of 300.

    This is the Census Bureau's own published test for comparing two estimates: the difference is
    distinguishable when it exceeds the square root of the sum of the squared margins. Nothing
    clever, and it is the check nobody runs.

    Returns a dict with ``differs`` (bool), the ``difference``, and ``threshold`` it had to beat.

    Use it before saying one place is worse than another on survey data. If it comes back False,
    the honest statement is that the two cannot be separated by this data -- which is a finding,
    not a failure.
    """
    a, b = float(a), float(b)
    moe_a, moe_b = abs(float(moe_a)), abs(float(moe_b))
    difference = abs(a - b)
    threshold = (moe_a ** 2 + moe_b ** 2) ** 0.5
    return {
        "differs": bool(difference > threshold),
        "difference": round(difference, 4),
        "threshold": round(threshold, 4),
    }


def who_it_serves(units, selected_column, group_columns, population_column=None):
    """Who is inside the chosen set and who is outside it, by group.

    The question this system exists to support is who gets helped first, so an answer that never
    checks who it selected has skipped the part that matters. This computes, for each named
    group, its share of the selected units against its share everywhere else, and the ratio
    between them.

    ``group_columns`` are counts by group -- the SVI and ACS both publish these per tract.
    ``population_column`` is the denominator; without it the group counts are summed to make one.

    A ratio above 1 means the group is overrepresented in what was chosen relative to the rest of
    the region. This is a description of the selection, not a judgement about it: a priority set
    for flood risk *should* overrepresent people in floodplains. What it is for is noticing when
    the answer under-serves a group the request was meant to protect -- a set built from a mapped
    hazard layer inherits that layer's blind spots, and this measures the answer, not the map.
    """
    missing = [c for c in list(group_columns) + ([population_column] if population_column else [])
               if c not in units.columns]
    if missing:
        raise ValueError(
            "no column(s) %s on the units; got: %s" % (missing, list(units.columns))
        )
    if selected_column not in units.columns:
        raise ValueError(
            "no column %r to say what was selected; got: %s"
            % (selected_column, list(units.columns))
        )

    mask = units[selected_column].astype(bool)
    if not mask.any():
        raise ValueError("nothing was selected, so there is nobody to compare.")
    if mask.all():
        raise ValueError(
            "every unit was selected, so there is no comparison to make -- the chosen set and "
            "the region are the same thing."
        )

    inside, outside = units[mask], units[~mask]
    out = {}
    for group in group_columns:
        in_n, out_n = float(inside[group].sum()), float(outside[group].sum())
        if population_column:
            in_d, out_d = float(inside[population_column].sum()), float(
                outside[population_column].sum())
        else:
            in_d = float(inside[list(group_columns)].sum().sum())
            out_d = float(outside[list(group_columns)].sum().sum())
        in_share = in_n / in_d if in_d else 0.0
        out_share = out_n / out_d if out_d else 0.0
        out[group] = {
            "share_selected": round(in_share, 4),
            "share_elsewhere": round(out_share, 4),
            "ratio": round(in_share / out_share, 3) if out_share else None,
        }
    return out


def metric(frame, operation="distance"):
    """Return the frame in a projected CRS where ``operation`` is meaningful.

    Area, length, distance and buffer are all meaningless in degrees, and computing them anyway
    returns a plausible number rather than an error. This raises when the layer declares no CRS
    at all, estimates an appropriate UTM zone from the layer's own extent when it is geographic,
    and rejects Web Mercator for area specifically -- it is conformal, so areas inflate with
    latitude and the result looks entirely reasonable.

    Reprojection is the single most expensive thing to get wrong here, so use this rather than
    picking an EPSG code yourself.
    """
    from beacon.spatial.crs import ensure_metric

    return ensure_metric(frame, operation)


def same_crs(left, right):
    """Bring two layers into one coordinate system before combining them.

    Overlaying layers in different systems produces an empty or nonsensical result rather than
    an error, which is the failure :func:`joined_well` exists to catch after the fact. This
    prevents it. Returns both layers, reprojected.
    """
    from beacon.spatial.crs import ensure_shared_crs

    return ensure_shared_crs(left, right)


def measure(frame, what):
    """Attribute-level geometry: the size of each unit on its own.

    ``what`` is "area_km2", "length_km" or "perimeter_km". Returns a Series aligned to the frame.

    Length matters because a unit of analysis is not always a polygon -- a road segment has a
    length and no meaningful area, and reporting its area instead is a category error rather
    than an approximation. The frame is projected first, so the number is in real units.
    """
    if what not in ("area_km2", "length_km", "perimeter_km"):
        raise ValueError(
            "what must be 'area_km2', 'length_km' or 'perimeter_km'. Got %r." % (what,)
        )
    work = metric(frame, "area" if what == "area_km2" else "length")
    if what == "area_km2":
        return work.geometry.area / 1_000_000
    if what == "length_km":
        return work.geometry.length / 1000
    return work.geometry.boundary.length / 1000


def relates(left, right, how):
    """Topological relation between two layers: which of ``left`` relates to any of ``right``.

    ``how`` is "contains", "within", "intersects", "touches" or "crosses". Returns a boolean
    Series aligned to ``left``.

    These are different questions and are easy to swap by accident. "Contains" asks whether the
    left geometry wholly encloses a right one; "within" is its mirror; "intersects" is true for
    any overlap at all including a shared edge; "touches" is true only when they share a
    boundary and no interior. A shelter inside a flood zone and a shelter on its edge are
    different situations, and only the predicate distinguishes them.

    Both layers are brought into one CRS first, because a predicate evaluated across two
    coordinate systems returns all-False rather than an error.
    """
    valid = ("contains", "within", "intersects", "touches", "crosses")
    if how not in valid:
        raise ValueError("how must be one of %s. Got %r." % (", ".join(valid), how))

    left_aligned, right_aligned = same_crs(left, right)
    combined = right_aligned.geometry.union_all() if hasattr(
        right_aligned.geometry, "union_all") else right_aligned.geometry.unary_union
    return getattr(left_aligned.geometry, how)(combined)


def nearest_to(targets, candidates, target_id=None, candidate_id=None, k=1):
    """For each target, which candidates are nearest, and how far -- computed, not guessed.

    This is the comparative question operational work actually asks: which shelters serve the
    worst-hit neighbourhoods, which hospitals cover the exposed facilities, which of these is
    closest to that. Answering it needs a distance computed for every pair and then compared,
    which is exactly the kind of multi-step comparison a language model will otherwise assert
    from the look of a map.

    Distances are true geometry-to-geometry in metres, converted to kilometres, in a projected
    CRS. ``k`` is how many nearest candidates to return per target. Returns a DataFrame with one
    row per target-candidate pair, ordered by target then distance.
    """
    import geopandas as _gpd
    import pandas as _pd

    if k < 1:
        raise ValueError("k must be at least 1; asking for the nearest zero of anything is not "
                         "a question.")

    left, right = same_crs(targets, candidates)
    left = metric(left, "distance")
    right = right.to_crs(left.crs)

    left_key = target_id or (left.columns[0] if len(left.columns) else "target")
    right_key = candidate_id or (right.columns[0] if len(right.columns) else "candidate")

    rows = []
    for _, target in left.iterrows():
        distances = right.geometry.distance(target.geometry)
        order = distances.nsmallest(min(k, len(right)))
        for position, (index, metres) in enumerate(order.items(), start=1):
            rows.append({
                "target": target.get(left_key, index),
                "candidate": right.loc[index].get(right_key, index),
                "rank": position,
                "km": round(float(metres) / 1000, 4),
            })
    return _pd.DataFrame(rows)


def joined_well(frame, columns):
    """Report how much of a join actually landed, and refuse a join that matched nothing.

    A join that matches nothing does not raise. It returns the right number of rows with the
    joined columns full of nulls, every later step runs cleanly, and the answer is computed from
    an empty column. Distilled from controlled agent runs elsewhere, this is described as the
    classic "it ran fine" disaster, and a wrong CRS or a wrong predicate is usually the cause.

    Call it on the frame straight after any join, naming the columns that came from the right
    side. Returns the coverage of each -- the share of rows that got a value. A column that is
    entirely empty raises, because there is no reading of that which is a result.
    """
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(
            "no column(s) %s on the joined frame; got: %s" % (missing, list(frame.columns))
        )
    if len(frame) == 0:
        raise ValueError("the joined frame has no rows at all, so nothing matched.")

    coverage = {}
    empty = []
    for column in columns:
        filled = int(frame[column].notna().sum())
        coverage[column] = {
            "matched": filled,
            "of": int(len(frame)),
            "coverage": round(filled / len(frame), 4),
        }
        if filled == 0:
            empty.append(column)

    if empty:
        raise ValueError(
            "the join matched nothing for %s -- every row is empty. The frame still has its "
            "rows, so everything after this would run cleanly on no data. Check that both "
            "sides share a coordinate reference system and that the key or predicate is the "
            "one you meant." % (", ".join(repr(c) for c in empty),)
        )
    return coverage


def _contiguous_groups(geometry):
    """How many connected groups a set of geometries forms, by walking their adjacency.

    Union-and-count-the-parts is the obvious implementation and it answers a different question:
    it counts the polygons the dissolved shape is drawn with. Those differ whenever a unit is
    itself multi-part, and whenever two units meet at a single point -- adjacent, but not
    unionable into one polygon. Both are ordinary in census geography on a coast.

    Uses the same predicate as ``touching`` so the two numbers cannot contradict each other:
    if every unit touches another, this is one group.
    """
    geoms = list(geometry)
    if not geoms:
        return 0
    parent = list(range(len(geoms)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    try:  # a spatial index turns this from quadratic into something a large county survives
        import geopandas as _gpd

        frame = _gpd.GeoSeries(geoms)
        left, right = frame.sindex.query(frame, predicate="intersects")
        pairs = zip(left, right)
    except Exception:  # noqa: BLE001 -- any index trouble falls back to the plain comparison
        pairs = ((i, j) for i in range(len(geoms)) for j in range(len(geoms))
                 if i < j and geoms[i].intersects(geoms[j]))

    for i, j in pairs:
        if i == j:
            continue
        a, b = root(int(i)), root(int(j))
        if a != b:
            parent[a] = b
    return len({root(i) for i in range(len(geoms))})


def spatial_pattern(units, selected_column=None, selected=None):
    """Compute where the chosen units actually are. Returns numbers, not a description.

    A ranking is an ATTRIBUTE operation: the geometry is a lookup key, and the answer would be
    the same if the map were shuffled. The three things that are not attributes -- how far apart
    the chosen units are, whether they touch, and where they sit in the region -- are what make
    an answer geographic, and a language model asked to describe them without computing them
    will produce a fluent and entirely invented answer. That is measured behaviour, and this
    system has done it: one run reported clusters and kilometre distances with no geometry
    operation anywhere in its code.

    So this returns the numbers rather than asking for a description of them. Say what the
    numbers mean; do not say anything this did not return.

    Give either ``selected_column`` (a boolean column on ``units``) or ``selected`` (a list of
    values matching the frame's index or first column). Returns a dict:

    * ``pieces`` -- how many contiguous groups the chosen units form: the number of connected
      components of the graph joining any two chosen units that meet. Twelve touching units are
      a corridor to stage around; twelve scattered ones are twelve problems. It cannot exceed
      ``units_selected``, and a selection whose units all touch is one piece however many
      separate polygons the shapes are drawn with.
    * ``touching`` -- how many chosen units share a boundary with another chosen unit.
    * ``gap_km_mean`` / ``gap_km_max`` -- true edge-to-edge distance from each chosen unit to
      the nearest other chosen one. Zero when they touch, which is the honest answer and is not
      what a centroid comparison gives.
    * ``centre_km_mean`` -- centre-to-centre distance to the nearest other chosen unit. Reported
      alongside because "how spread out are they" and "how far apart are they" are different
      questions and answering one with the other overstates isolation.
    * ``spread_km`` -- the greatest distance between any two chosen units.
    * ``offset_km`` and ``bearing`` -- how far the chosen units' centre sits from the centre of
      all units, and in which direction. This is what "concentrated in the north-east" means
      when it is measured rather than guessed.
    * ``share_of_area`` -- the chosen units' share of the total area.
    """
    import numpy as _np

    frame = units
    if selected_column is not None:
        if selected_column not in frame.columns:
            raise ValueError(
                "no column %r on the units; got: %s" % (selected_column, list(frame.columns))
            )
        mask = frame[selected_column].astype(bool)
    elif selected is not None:
        key = frame.columns[0]
        mask = frame[key].astype(str).isin({str(v) for v in selected})
    else:
        raise ValueError(
            "give selected_column= (a boolean column) or selected= (the identifiers of the "
            "chosen units). Without one of them there is no selection to describe."
        )

    chosen = frame[mask]
    if chosen.empty:
        raise ValueError("no units were selected, so there is no pattern to compute.")

    # Distances and areas are meaningless in degrees, so everything below is metric.
    crs = frame.crs
    work = frame if (crs is not None and not crs.is_geographic) else frame.to_crs(
        frame.estimate_utm_crs()
    )
    picked = work[mask.values]

    dissolved = picked.geometry.union_all() if hasattr(picked.geometry, "union_all") \
        else picked.geometry.unary_union

    # Contiguous GROUPS, counted over the adjacency graph -- not parts of the dissolved shape.
    # Counting the parts is what this did until it was checked against a selection of ten units
    # and reported twelve of them, which cannot happen. Two causes, and the second is the large
    # one: a single tract may itself be multi-part (a key, an island, a tract split by water),
    # and two units meeting at one point are adjacent but cannot union into one polygon, since
    # a valid polygon may not be pinched. On one real selection of 71 units the part count said
    # 60 where the groups numbered 11.
    pieces = _contiguous_groups(picked.geometry)

    touching = 0
    if len(picked) > 1:
        for i, geom in enumerate(picked.geometry):
            others = picked.geometry.drop(picked.geometry.index[i])
            if others.touches(geom).any() or others.intersects(geom).any():
                touching += 1

    # True geometry-to-geometry distance, not distance between centroids. Two adjacent
    # polygons are zero apart; their centroids are not, and reporting the centroid separation
    # as "distance to the nearest one" overstates how isolated everything is. Both are useful
    # and they answer different questions, so both are returned under their own names.
    centres = picked.geometry.centroid
    if len(picked) > 1:
        import geopandas as _gpd

        edges = _gpd.GeoDataFrame(geometry=picked.geometry.reset_index(drop=True))
        joined = _gpd.sjoin_nearest(
            edges, edges, how="left", distance_col="__d", exclusive=True
        )
        nearest = joined.groupby(level=0)["__d"].min().to_numpy()

        coords = _np.column_stack([centres.x.to_numpy(), centres.y.to_numpy()])
        diff = coords[:, None, :] - coords[None, :, :]
        centre_dist = _np.sqrt((diff ** 2).sum(-1))
        _np.fill_diagonal(centre_dist, _np.inf)
        centre_nearest = centre_dist.min(axis=1)
        _np.fill_diagonal(centre_dist, 0.0)
        spread = float(centre_dist.max())
    else:
        nearest = _np.array([float("nan")])
        centre_nearest = _np.array([float("nan")])
        spread = 0.0

    all_centre = work.geometry.union_all().centroid if hasattr(work.geometry, "union_all") \
        else work.geometry.unary_union.centroid
    picked_centre = dissolved.centroid
    dx = picked_centre.x - all_centre.x
    dy = picked_centre.y - all_centre.y
    offset = float((dx ** 2 + dy ** 2) ** 0.5)
    compass = ["east", "north-east", "north", "north-west",
               "west", "south-west", "south", "south-east"]
    bearing = compass[int(round(_np.degrees(_np.arctan2(dy, dx)) % 360 / 45)) % 8]

    total_area = float(work.geometry.area.sum())
    return {
        "units_selected": int(len(picked)),
        "units_total": int(len(work)),
        "pieces": int(pieces),
        "touching": int(touching),
        # Edge to edge: how far you would actually travel between them. Zero for neighbours.
        "gap_km_mean": None if _np.isnan(nearest).all() else round(
            float(_np.nanmean(nearest)) / 1000, 3),
        "gap_km_max": None if _np.isnan(nearest).all() else round(
            float(_np.nanmax(nearest)) / 1000, 3),
        # Centre to centre: how far apart they sit, which is what "spread out" means.
        "centre_km_mean": None if _np.isnan(centre_nearest).all() else round(
            float(_np.nanmean(centre_nearest)) / 1000, 3),
        "spread_km": round(spread / 1000, 3),
        "offset_km": round(offset / 1000, 3),
        "bearing": bearing if offset > 0 else "centred",
        "share_of_area": round(float(picked.geometry.area.sum()) / total_area, 4)
        if total_area else None,
    }


def areal_interpolate(source, target, value_column, kind, method, weights=None,
                      weight_column=None):
    """Move a value from one set of polygons onto another that does not line up with it.

    Public data arrives on whatever unit its publisher chose. A county rate, a ZIP-code count and
    a tract index do not share boundaries, and joining them is not a lookup. Giving every tract
    its county's value is the usual shortcut and it is wrong in a specific way: every tract in
    the county then carries one number, so the ranking separates them into one group and any
    within-county pattern is gone.

    ``kind`` says what sort of quantity this is, and it changes the arithmetic completely.
    There is no default because guessing it produces a plausible number either way:

    * ``"extensive"`` -- a count or a total that adds up. Population, dollars of expected loss,
      number of households. Split it between the pieces and sum.
    * ``"intensive"`` -- a rate, a density, a percentile, an index. A vulnerability percentile,
      a share unemployed. Never split these: a tract does not get a fraction of a percentile.
      They are averaged, weighted by how much of each source lands in the target.

    ``method`` is the choice worth recording, so read it through choice() and pass it here:

    * ``"areal"`` -- split by overlapping area. Assumes the quantity is spread evenly inside the
      source polygon, which for anything about people it is not.
    * ``"population_and_area"`` -- weight by the population that actually falls in each piece,
      taken from ``weights``/``weight_column``. Compared against address-level ground truth this
      beat centroid assignment, population-weighted centroids, plain areal weighting and
      geostatistical interpolation, and it is the simplest of the accurate ones.

    ``weights`` is a finer polygon layer carrying ``weight_column`` -- census tracts with a
    population count is the usual one, and you have already fetched it. Required for
    ``population_and_area``.

    Returns ``target`` with one added column, ``value_column``, holding the interpolated value.
    """
    import geopandas as _gpd

    if kind not in ("extensive", "intensive"):
        raise ValueError(
            "kind must be 'extensive' (a count that adds up: people, dollars, households) or "
            "'intensive' (a rate, index or percentile, which is averaged and never split). "
            "Got %r. There is no default because the wrong one still produces a number."
            % (kind,)
        )
    if method not in ("areal", "population_and_area"):
        raise ValueError(
            "method must be 'areal' or 'population_and_area'. Got %r. Read it through "
            "beacon_ws.choice() so the run can report what the other one would have given."
            % (method,)
        )
    if value_column not in source.columns:
        raise ValueError(
            "no column %r on the source layer; got: %s" % (value_column, list(source.columns))
        )
    if method == "population_and_area":
        if weights is None or not weight_column:
            raise ValueError(
                "population_and_area needs weights= (a finer polygon layer, usually tracts) and "
                "weight_column= (the population count on it). Without them there is nothing to "
                "weight by, and the result would be plain areal weighting under another name."
            )
        if weight_column not in weights.columns:
            raise ValueError(
                "no column %r on the weights layer; got: %s"
                % (weight_column, list(weights.columns))
            )

    # Areas and overlaps are meaningless in degrees, so everything is compared in the target's
    # CRS if it is projected, and otherwise in an equal-area projection chosen for the data.
    work_crs = target.crs
    if work_crs is None or work_crs.is_geographic:
        work_crs = target.estimate_utm_crs()
    src = source.to_crs(work_crs).copy()
    tgt = target.to_crs(work_crs).copy()

    src["__sid"] = range(len(src))
    tgt["__tid"] = range(len(tgt))

    pieces = _gpd.overlay(
        src[["__sid", value_column, "geometry"]], tgt[["__tid", "geometry"]], how="intersection"
    )
    if pieces.empty:
        raise ValueError(
            "the two layers do not overlap at all once projected. Check they cover the same "
            "place before interpolating between them."
        )
    pieces["__w"] = pieces.geometry.area

    if method == "population_and_area":
        wts = weights.to_crs(work_crs)[[weight_column, "geometry"]].copy()
        wts["__warea"] = wts.geometry.area
        fine = _gpd.overlay(pieces, wts, how="intersection")
        # A weight polygon straddling a piece contributes the share of itself that landed there.
        fine["__w"] = fine[weight_column] * (fine.geometry.area / fine["__warea"])
        pieces = fine.groupby(["__sid", "__tid"], as_index=False).agg(
            {"__w": "sum", value_column: "first"}
        )
        if pieces["__w"].sum() == 0:
            raise ValueError(
                "every weight came out zero, so this would silently become areal weighting. "
                "Check %r actually holds a population count." % (weight_column,)
            )

    if kind == "extensive":
        # Each source polygon hands out its value in proportion to where its weight went.
        totals = pieces.groupby("__sid")["__w"].transform("sum")
        pieces["__share"] = pieces[value_column] * (pieces["__w"] / totals.replace(0, 1))
        out = pieces.groupby("__tid")["__share"].sum()
    else:
        # A weighted mean. Splitting a rate between pieces would invent quantities that do not
        # exist -- half a percentile is not a thing.
        pieces["__num"] = pieces[value_column] * pieces["__w"]
        grouped = pieces.groupby("__tid")[["__num", "__w"]].sum()
        out = grouped["__num"] / grouped["__w"].replace(0, 1)

    result = target.copy()
    result[value_column] = result.reset_index(drop=True).index.map(out).astype(float)
    return result


def save_number(value, what, headline="__unset__", sections="__unset__"):
    """Hand back an answer that is one number, not a ranked set of places.

    Some questions do not have a priority list as their answer. "How many hospitals sit inside
    the 100-year floodplain", "what share of the county's expected annual loss falls on the most
    deprived fifth", "how many people are more than thirty minutes from a shelter" -- each of
    those is a quantity, and answering it with a ranking answers a question nobody asked.

    ``what`` says what the number IS, including its units: "hospitals inside the 100-year
    floodplain", "share of expected annual loss", "people over thirty minutes from a shelter".
    A bare number is not an answer.

    The rest of the run is unchanged. The number is recomputed under every alternative you
    recorded, exactly as a ranking would be, and how far it moves is what the choice cost. Read
    every discretionary value through beacon_ws.choice() as you would for any other analysis.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            "save_number takes a single number. Got %r. If your answer is a set of places, use "
            "save_result instead; if it is a table, it is not a number." % (value,)
        )
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(
            "the answer is %r, which is not a usable number. A computation that produced NaN or "
            "an infinity has gone wrong upstream -- find out why rather than reporting it."
            % (value,)
        )
    if not str(what).strip():
        raise ValueError(
            "say what the number is, with its units: 'hospitals inside the floodplain', not "
            "'count'. A bare number tells a reader nothing."
        )

    if headline == "__unset__":
        headline = ""
    if sections == "__unset__":
        sections = None

    # Written into the same file a ranking uses, one row, so everything that reads a result
    # keeps working. What tells the two apart is `kind` in the metadata, and the parts of the
    # run that only make sense for a set of places read that before assuming one.
    import pandas as _pd

    _pd.DataFrame({"unit": ["(the answer)"], "score": [number]}).to_csv(
        os.path.join(_HERE, "result.csv"), index=False
    )
    with open(os.path.join(_HERE, "result_meta.json"), "w") as handle:
        json.dump(
            {
                "kind": "number",
                "unit_column": None,
                "score_column": None,
                "what": what,
                "units": "",
                "value": number,
                "geometry_from": None,
                "headline": str(headline).strip(),
                "sections": sections,
                "objectives": None,
            },
            handle,
        )
    return number


#: Fewest units at which the non-dominated share is worth reading. Below it the measure is
#: dominated by how few points there are rather than by how they sit.
MINIMUM_UNITS_TO_JUDGE_A_FRONTIER = 10


_DIRECTION_WORDS = {
    "max", "maximize", "maximise", "higher", "high", "desc", "descending", "more",
    "min", "minimize", "minimise", "lower", "low", "asc", "ascending", "less",
}


def _objective_from_triple(entry, frame):
    """Read a three-item objective by what each item is, not by where it sits.

    The documented order is (name, column, direction), and the order people actually write
    is (column, direction, plain words): the column first because it is what they just
    computed, the direction next to it, the label last. Two live runs each spent two turns
    being refused for that. The three items are distinguishable on their own -- one is a
    direction word, one is a column of the frame -- so positional reading is kept only for a
    triple where they are not.
    """
    items = list(entry)
    columns = set(getattr(frame, "columns", []))
    direction_at = [i for i, x in enumerate(items) if str(x).strip().lower() in _DIRECTION_WORDS]
    column_at = [i for i, x in enumerate(items) if x in columns]
    if len(direction_at) == 1 and len(column_at) >= 1:
        d = direction_at[0]
        c = next((i for i in column_at if i != d), None)
        if c is not None:
            n = next(i for i in range(3) if i not in (d, c))
            return {"name": items[n], "column": items[c], "direction": items[d]}
    return {"name": items[0], "column": items[1], "direction": items[2]}


def _refuse_if_frontier_is_degenerate(frame, objectives, entry, score_column):
    """Refuse an objective pointing at the score only when it flattens the frontier.

    A frontier holding nearly every unit tells a reader nothing: it says no unit can be dismissed,
    which is true of any set once the axes stop discriminating. The threshold is deliberately
    loose because a genuinely informative frontier is usually a small fraction of the units, and
    the failure this catches is total rather than marginal.
    """
    columns, directions = [], []
    for candidate in objectives:
        if isinstance(candidate, (list, tuple)) and len(candidate) == 3:
            candidate = {"name": candidate[0], "column": candidate[1], "direction": candidate[2]}
        if not isinstance(candidate, dict):
            return
        column, direction = candidate.get("column"), str(candidate.get("direction", "")).lower()
        if column not in frame.columns:
            return
        columns.append(column)
        directions.append(-1.0 if direction.startswith("min") else 1.0)
    if len(columns) < 2:
        return

    import pandas as pd  # the sandbox helper imports lazily; the module namespace is minimal

    values = frame[columns].apply(pd.to_numeric, errors="coerce")
    if values.isna().all().any():
        return
    signed = (values * directions).to_numpy(dtype=float)
    rows = signed.shape[0]

    # Below this the share means nothing: with two units both are non-dominated whatever the
    # numbers say, and with a handful the fraction swings on one point. Too few units to measure
    # is not evidence that the frontier is fine, so the refusal stands rather than being waived.
    if rows < MINIMUM_UNITS_TO_JUDGE_A_FRONTIER:
        raise ValueError(
            "objective %r names %r, the column you ranked by, and there are only %d unit(s) -- "
            "too few to tell an informative frontier from one holding everything. Objectives are "
            "the RAW quantities the score blends, not the blend itself; name the underlying "
            "column instead." % (entry["name"], score_column, rows)
        )

    non_dominated = 0
    for i in range(rows):
        others = signed[[j for j in range(rows) if j != i]]
        if others.size and ((others >= signed[i]).all(axis=1) & (others > signed[i]).any(axis=1)).any():
            continue
        non_dominated += 1

    if non_dominated / rows >= 0.9:
        raise ValueError(
            "objective %r names %r, the column you ranked by, and the frontier that produces "
            "holds %d of %d units. A frontier that cannot dismiss anything says nothing. "
            "Objectives are the RAW quantities the score blends, not the blend itself; name the "
            "underlying column instead."
            % (entry["name"], score_column, non_dominated, rows)
        )


def save_result(frame, unit_column, score_column, what, units, geometry_from="__unset__",
                headline="__unset__", objectives="__unset__", sections="__unset__"):
    """Hand back the result this run produced, whatever its unit of analysis is.

    ``unit_column`` names the column identifying each thing being scored -- a census tract's
    GEOID, a hospital's facility id, a road segment, a hex cell. ``score_column`` names the
    quantity to order by, descending. ``what`` says in a few words what that quantity IS
    ("annual expected loss in dollars", "hours until egress"), because a bare number called
    "score" tells a reader nothing about what a high one means.

    ``headline`` is your own account of the answer, in two or three sentences, and it is the
    first thing anyone reads. Everything else on the page is generated from the numbers; this is
    the part where you say what they mean. A good one does three things: **names the specific
    units at the top and what separates them from the rest**, **says what someone could do about
    it**, and **states the one caveat that would change the reading**. Write it for the person
    who asked, not for a reviewer of the method.

    Not this: "25 hospitals were ranked by earthquake expected annual loss weighted by bed
    capacity." That is the column header restated, and the reader can see it.

    This: "Loma Linda University Medical Center and its East Campus top the list, and between
    them they hold 1,665 of the county's hospital beds in tracts with the highest modelled
    earthquake loss in San Bernardino -- so a single event affecting that campus reaches more
    inpatients than the next eight hospitals combined. Both sit on the San Andreas corridor.
    Worth noting: the ranking uses tract-level loss, so hospitals in the same tract score
    identically and the order within a tract is not meaningful."

    ``geometry_from`` names the staged layer whose rows carry these units' geometry, so the map
    can be drawn from the data you already fetched. Give it whenever the units have a location.
    Without it the output stage has to *search* every staged layer for one whose column name
    matches ``unit_column`` and hope it holds geometry, and when that search comes up empty the
    run produces no map and says nothing about why -- a hospitals run shipped with only the
    sweep-frequency plot for exactly this reason. You know which layer the units came from; say
    so rather than leaving it to be guessed.

    ``units`` names what the things are, in plain plural words -- "hospitals", "census tracts",
    "road segments", "hex cells". Required, with no default, because every default here is a
    guess about the task. Deriving it from the column gave "3 facility ids ranked"; special-casing
    GEOID back to "census tracts" put the assumption this function exists to remove into its own
    fallback. You know what you scored; say so.

    ``sections`` is your own account of the answer, in whatever parts the question calls for. A
    list of ``{"heading": ..., "body": ...}``, rendered at the top of the report in the order you
    give. Use it when the answer has structure the headline cannot carry -- what the pattern is,
    what it means for the places named, what someone should look at first, what you could not
    resolve. Write the headings for the person who asked, not as section labels: "Where the risk
    concentrates", not "Spatial distribution".

    What follows your sections is fixed and is not yours to write: the choices you recorded, what
    each one moved, what a person was asked, and what the independent checks found. Those are the
    evidence for the answer rather than the answer, and a reader has to be able to find them in
    the same place in every run.

    ``objectives`` is how you say the answer balances competing things rather than measuring one.
    Give it when the request weighs two goals against each other -- economic loss against social
    vulnerability, immediate life-safety against long-term recovery -- and the single score you
    ranked by is a blend of them. It is a list of at least two entries, each naming the plain
    words for the objective, the column holding its raw value, and whether a higher value is
    better or worse:

        objectives=[
            {"name": "economic loss", "column": "EAL_VALT", "direction": "max"},
            {"name": "social vulnerability", "column": "RPL_THEMES", "direction": "max"},
        ]

    Use the RAW columns, not the blended score: the point is to recover what the blend traded
    away. ``direction`` is "max" when a higher value means higher priority and "min" when it
    means lower, and it has no default because a frontier computed with a direction inverted is
    wrong in a way that still looks like an answer.

    What it buys: the system computes the non-dominated set and the full weight sweep from these
    columns, so the run delivers a trade-off curve alongside the ranking, and every position a
    person could take on the weighting maps to a selection that was actually computed. Without
    it the run reports one weighting and cannot say what a different one would have chosen.

    The unit is a parameter and not a constant on purpose. A signature that names the output --
    requiring a census-tract GEOID, say -- freezes the task no matter what the prompt allows,
    because a request about hospitals, road segments or shelters then has nowhere to put its
    answer. ``objectives`` widens the same seam one step further: without it the answer shape is
    one set of units carrying one scalar, and a trade-off curve has nowhere to go.
    """
    if unit_column not in frame.columns:
        raise ValueError(
            "no column %r to identify the units; got: %s" % (unit_column, list(frame.columns))
        )
    if score_column not in frame.columns:
        raise ValueError(
            "no column %r to score by; got: %s" % (score_column, list(frame.columns))
        )
    if not str(what).strip():
        raise ValueError(
            "say what the score is: a number called 'score' tells a reader nothing about what a "
            "high one means"
        )
    if not str(units).strip():
        raise ValueError(
            "say what you scored, in plain plural words -- 'hospitals', 'census tracts', "
            "'road segments'. The column name is for the join; this is for the reader."
        )
    # Wanted, not required. Neither makes an answer wrong -- a run without them is thinner, and
    # the report says which was missing. Refusing on them cost the agent its step budget: it
    # cannot tell an omitted argument from corrupted code, and one run concluded "the system is
    # adding markdown code fences that I'm not typing" and rewrote its formatting eight times.
    if headline == "__unset__":
        headline = ""
    if geometry_from == "__unset__":
        geometry_from = None
    if geometry_from is not None and not str(geometry_from).strip():
        raise ValueError(
            "geometry_from was given but empty. Name the staged layer the units came from, or "
            "leave it out entirely if these units genuinely have no location."
        )

    # Validated strictly, unlike headline and geometry_from above. Those only make a run
    # thinner; a frontier built from the wrong column, or with a direction inverted, is a
    # confident wrong answer about what the analysis traded away.
    if sections == "__unset__":
        sections = None
    if sections is not None:
        if not isinstance(sections, (list, tuple)):
            raise ValueError(
                "sections is a list of {'heading': ..., 'body': ...} entries. Got: %r"
                % (sections,)
            )
        cleaned_sections = []
        for entry in sections:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                entry = {"heading": entry[0], "body": entry[1]}
            if isinstance(entry, dict) and entry.get("body") is None:
                # "text" and "content" mean the same thing here, and a run has been lost at the
                # last step for using one of them. The name a caller reaches for is not worth a
                # failed analysis when the intent is unambiguous.
                for alias in ("text", "content", "prose"):
                    if entry.get(alias):
                        entry = {**entry, "body": entry[alias]}
                        break
            if not isinstance(entry, dict) or not entry.get("heading") or not entry.get("body"):
                raise ValueError(
                    "each section needs a 'heading' and a 'body', both non-empty. Got: %r"
                    % (entry,)
                )
            cleaned_sections.append(
                {"heading": str(entry["heading"]).strip(), "body": str(entry["body"]).strip()}
            )
        sections = cleaned_sections

    if objectives == "__unset__":
        objectives = None
    if objectives is not None:
        if isinstance(objectives, dict):
            raise ValueError(
                "objectives is a LIST, not a mapping, because each entry needs a direction as "
                "well as a column. Instead of {'loss': 'EAL_VALT'} write "
                "[{'name': 'loss', 'column': 'EAL_VALT', 'direction': 'max'}, ...], using "
                "'max' when a higher value means higher priority and 'min' when a lower one "
                "does. Got: %r" % (objectives,)
            )
        if not isinstance(objectives, (list, tuple)) or len(objectives) < 2:
            raise ValueError(
                "objectives must be a list of at least two entries -- a trade-off needs "
                "something to trade against. Got: %r" % (objectives,)
            )
        cleaned = []
        seen_columns = []
        for entry in objectives:
            # A three-item sequence says the same thing unambiguously, and is a natural way to
            # write it. Accepted rather than refused: the shape is not in doubt, and the whole
            # cost of refusing is a step spent rewriting something that was already clear.
            if isinstance(entry, (list, tuple)) and len(entry) == 3:
                entry = _objective_from_triple(entry, frame)
            if not isinstance(entry, dict):
                raise ValueError(
                    "each objective is a dict with 'name', 'column' and 'direction', or a "
                    "(name, column, direction) triple. Got: %r" % (entry,)
                )
            missing = [k for k in ("name", "column", "direction") if not entry.get(k)]
            if missing:
                raise ValueError(
                    "objective %r is missing %s. Every objective needs the plain-words name, "
                    "the column holding its RAW value, and 'max' if a higher value means higher "
                    "priority or 'min' if it means lower."
                    % (entry.get("name") or entry, ", ".join(missing))
                )
            # Synonyms are unambiguous, so they are translated rather than refused. Only a
            # direction whose MEANING is unclear is an error, because that is the one that
            # silently inverts a frontier.
            direction = str(entry["direction"]).strip().lower()
            direction = {
                "max": "max", "maximize": "max", "maximise": "max", "higher": "max",
                "high": "max", "desc": "max", "descending": "max", "more": "max",
                "min": "min", "minimize": "min", "minimise": "min", "lower": "min",
                "low": "min", "asc": "min", "ascending": "min", "less": "min",
            }.get(direction, direction)
            if direction not in ("max", "min"):
                raise ValueError(
                    "objective %r has direction %r, which could mean either thing. Use 'max' "
                    "if a HIGHER value means higher priority, or 'min' if a LOWER value does. "
                    "There is no default because a frontier with a direction inverted is wrong "
                    "in a way that still looks like an answer."
                    % (entry["name"], entry["direction"])
                )
            entry = dict(entry, direction=direction)
            if entry["column"] not in frame.columns:
                raise ValueError(
                    "objective %r names column %r, which is not in the frame; got: %s"
                    % (entry["name"], entry["column"], list(frame.columns))
                )
            # Pointing an objective at a BLENDED score makes every unit non-dominated, so the
            # frontier comes back holding everything and reads as a rich answer. That is the
            # mistake the "use the RAW columns" instruction guards against.
            #
            # It does not follow from the column matching. An analysis that filters to the worst
            # on one quantity and then ranks the survivors by a second is ranking by one of its
            # own objectives, which is a legitimate shape and produces a perfectly informative
            # frontier. Refusing on the name alone rejected exactly that analysis, after it had
            # run, and every configuration of its replay with it.
            #
            # So the concern is measured rather than assumed: build the frontier these
            # objectives describe and refuse only if it really does hold nearly everything.
            if entry["column"] == score_column:
                _refuse_if_frontier_is_degenerate(frame, objectives, entry, score_column)
            if entry["column"] in seen_columns:
                raise ValueError(
                    "objective %r reuses column %r, which another objective already names. Two "
                    "objectives reading the same column cannot trade against each other."
                    % (entry["name"], entry["column"])
                )
            seen_columns.append(entry["column"])
            cleaned.append(
                {
                    "name": str(entry["name"]).strip(),
                    "column": entry["column"],
                    "direction": entry["direction"],
                }
            )
        objectives = cleaned

    out = frame[[unit_column, score_column]].rename(
        columns={unit_column: "unit", score_column: "score"}
    )
    out = out.dropna(subset=["score"]).sort_values("score", ascending=False)
    out.to_csv(os.path.join(_HERE, "result.csv"), index=False)

    # A separate file rather than extra columns on result.csv: everything downstream reads
    # result.csv expecting exactly unit and score, and widening it would have every reader
    # guess which columns are the answer.
    if objectives:
        wanted = [unit_column] + [o["column"] for o in objectives]
        wide = frame[wanted].rename(columns={unit_column: "unit"})
        wide = wide.rename(columns={o["column"]: o["name"] for o in objectives})
        wide.dropna().to_csv(os.path.join(_HERE, "objectives.csv"), index=False)

    with open(os.path.join(_HERE, "result_meta.json"), "w") as handle:
        json.dump(
            {
                "kind": "ranking",
                # These describe the table as delivered. result.csv is written with exactly
                # these two column names, so a reader who joins answer.json to ranking.csv
                # finds what the metadata says is there. The agent's own names are kept
                # beside them: they are the join keys into the staged layers, which still
                # carry the original columns, and the map is drawn through that join.
                "unit_column": "unit",
                "score_column": "score",
                "source_unit_column": unit_column,
                "source_score_column": score_column,
                "what": what,
                "units": str(units).strip(),
                "geometry_from": str(geometry_from).strip() if geometry_from else None,
                "headline": str(headline).strip(),
                "sections": sections,
                "objectives": objectives,
            },
            handle,
        )
    return len(out)

'''


@dataclass
class StagedLayer:
    """One layer written into the workspace, and what the agent needs to know to use it."""

    name: str
    path: Path
    format: str
    rows: int
    fields: list[str]
    epsg: int | None
    role: str
    source: str

    def as_index_entry(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "format": self.format,
            "rows": self.rows,
            "fields": self.fields,
            "epsg": self.epsg,
            "role": self.role,
            "source": self.source,
        }


#: The file types a figure the analysis draws is saved as, matched without regard to case.
FIGURE_SUFFIXES = (".png", ".jpg", ".jpeg", ".svg", ".pdf")


def figure_files(directory: str | Path) -> list[Path]:
    """The image files the analysis saved at the top of a workspace directory, by name.

    Only the top level is looked at, which is where code run in this directory saves a file it is
    given a bare name for. A staged layer, as the directory's ``layers.json`` lists them, is never
    a figure whatever its suffix, and a link is never followed: what is returned is a file that
    is really there. Read from the directory alone, so it needs no :class:`Workspace` around it.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return []
    staged: set[Path] = set()
    try:
        index = json.loads((directory / "layers.json").read_text())
    except (OSError, ValueError):
        index = {}
    for entry in index.values() if isinstance(index, dict) else ():
        recorded = Path(entry.get("path", "")) if isinstance(entry, dict) else Path("")
        staged.add((recorded if recorded.is_absolute() else directory / recorded).resolve())
    return sorted(
        path
        for path in directory.iterdir()
        if path.suffix.lower() in FIGURE_SUFFIXES
        and path.is_file()
        and not path.is_symlink()
        and path.resolve() not in staged
    )


class Workspace:
    """The sandbox working directory, and everything staged into or read out of it.

    Constructed around a directory the caller owns -- normally the one an
    :class:`~beacon.sandbox.ExecutionSandbox` was given via ``workdir``, so that staging and
    execution see the same files. This class creates the directory if it is missing and never
    removes it: its lifetime belongs to whoever opened the sandbox.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._layers: dict[str, StagedLayer] = {}
        self._adopt_existing()
        self._write_helper()

    def _adopt_existing(self) -> None:
        """Take over a directory a previous run staged into, rather than blanking it.

        Constructing a Workspace on an existing directory used to rewrite ``layers.json`` from
        an empty in-memory index, silently discarding every layer already on disk. Reopening a
        finished run to re-execute its analysis -- exactly what a what-if does -- therefore
        destroyed the data it was about to read, and the generated code failed with "no layer
        named ...". The files were never touched; only the index that points at them was.
        """
        index = self.directory / "layers.json"
        recorded: dict[str, Any] = {}
        if index.exists():
            try:
                recorded = json.loads(index.read_text())
            except (OSError, json.JSONDecodeError):
                recorded = {}
        if not recorded:
            self._rebuild_from_files()
            return
        for name, entry in recorded.items():
            path = Path(entry.get("path", ""))
            if not path.exists():
                # A run copied or shipped elsewhere carries the paths of the machine it ran
                # on. The file is beside the index either way, so it is looked for there,
                # first by the recorded relative path and then by name, before the layer and
                # its record are given up on.
                for candidate in (self.directory / path, self.directory / path.name):
                    if path.name and candidate.exists():
                        path = candidate
                        break
                else:
                    continue
            self._layers[name] = StagedLayer(
                name=name,
                path=path,
                format=entry.get("format", "parquet"),
                rows=int(entry.get("rows", 0)),
                fields=list(entry.get("fields", [])),
                epsg=entry.get("epsg"),
                role=entry.get("role", "unknown"),
                source=entry.get("source", ""),
            )

    def _rebuild_from_files(self) -> None:
        """Recover the index from the staged files themselves.

        The files are the data; the index only points at them. A directory holding three
        parquet layers and an empty ``layers.json`` has lost a pointer, not a dataset, and
        reporting no layers in that state would be a worse answer than reading them.

        This is not hypothetical: an earlier version of this class blanked the index of any
        directory it was constructed on, so a workspace could be left exactly this way by
        nothing more than being reopened.
        """
        import geopandas as gpd

        for path in sorted(self.directory.glob("*.parquet")):
            name = path.stem
            try:
                frame: Any = gpd.read_parquet(path)
                fmt = "geoparquet"
                epsg = frame.crs.to_epsg() if getattr(frame, "crs", None) is not None else None
            except Exception:  # noqa: BLE001 -- not a spatial layer, try it as a plain table
                try:
                    frame = pd.read_parquet(path)
                except Exception:  # noqa: BLE001 -- unreadable is not recoverable
                    continue
                fmt, epsg = "parquet", None
            self._layers[name] = StagedLayer(
                name=name,
                path=path,
                format=fmt,
                rows=int(len(frame)),
                fields=[str(c) for c in frame.columns],
                epsg=epsg,
                role="unknown",
                source="recovered from the staged file",
            )

    def _write_helper(self) -> None:
        (self.directory / "beacon_ws.py").write_text(_HELPER)
        self._write_index()
        if not (self.directory / "choices.json").exists():
            self.write_choices({})

    def write_choices(self, choices: dict[str, Any]) -> None:
        """Set the values ``beacon_ws.choice`` will return on the next execution.

        Called once with the agent's own recorded values, and then again per configuration by
        the sensitivity sweep. Rewriting a file rather than passing arguments is what lets the
        sweep re-execute the agent's code unchanged: the code asks for a choice by name and gets
        whatever this run of it is meant to see.
        """
        (self.directory / "choices.json").write_text(json.dumps(choices, indent=2, default=str))

    def read_choices(self) -> dict[str, Any]:
        path = self.directory / "choices.json"
        if not path.exists():
            return {}
        return dict(json.loads(path.read_text()))

    def _write_index(self) -> None:
        index = {name: layer.as_index_entry() for name, layer in self._layers.items()}
        # A file staged inside the workspace is recorded by its name there, so the index
        # still points at it after the run is copied or shipped somewhere else.
        for entry in index.values():
            try:
                entry["path"] = str(Path(entry["path"]).relative_to(self.directory))
            except ValueError:
                pass
        (self.directory / "layers.json").write_text(json.dumps(index, indent=2))

    @property
    def layers(self) -> dict[str, StagedLayer]:
        return dict(self._layers)

    def stage(
        self,
        name: str,
        data: gpd.GeoDataFrame | pd.DataFrame,
        *,
        role: str = "unknown",
        source: str = "",
    ) -> StagedLayer:
        """Write one layer into the workspace and index it under ``name``.

        A GeoDataFrame is written as GeoParquet and a plain DataFrame as parquet.

        This was GeoJSON, for legibility, on the reasoning that the analysis works at the scale
        of a county's tracts rather than a continent's. The first live agent-driven run fetched
        the whole national tract table -- 85,154 rows of the National Risk Index and its 470
        columns -- and GeoJSON turned that into a 3.3 GB file before anything had been analysed.
        The legibility argument was real but it was priced against a scale the agent was never
        obliged to respect, and an agent is exactly the component that will hand this function an
        input its author did not picture. GeoParquet is read by the same ``geopandas.read_file``
        the generated code already calls, so nothing downstream changes.

        Re-staging a name replaces it, so a caller correcting a layer does not leave the previous
        version behind for generated code to find.
        """
        if not name or not name.strip():
            raise ValueError("a staged layer needs a non-empty name")

        if isinstance(data, gpd.GeoDataFrame):
            path = self.directory / f"{name}.parquet"
            data.to_parquet(path, index=False)
            fmt = "geoparquet"
            epsg = data.crs.to_epsg() if data.crs is not None else None
        else:
            path = self.directory / f"{name}.parquet"
            data.to_parquet(path, index=False)
            fmt = "parquet"
            epsg = None

        layer = StagedLayer(
            name=name,
            path=path,
            format=fmt,
            rows=int(len(data)),
            fields=[str(c) for c in data.columns],
            epsg=epsg,
            role=role,
            source=source,
        )
        self._layers[name] = layer
        self._write_index()
        return layer

    def clear_ranking(self) -> None:
        """Delete any ranking left by a previous execution.

        The sensitivity sweep re-executes the same code many times in the same directory. Without
        this, a configuration whose code failed would be scored against the *previous*
        configuration's ranking, still sitting on disk -- a failure would read as a result
        identical to its predecessor, which is the most misleading possible answer.
        """
        path = self.directory / "ranking.csv"
        if path.exists():
            path.unlink()

    def read_result(self) -> pd.DataFrame:
        """Read back what the analysis produced, whatever it was scoring.

        Returns a frame with a ``unit`` column and a ``score`` column. ``unit`` holds whatever
        the analysis was about -- a tract, a hospital, a road segment -- and
        :meth:`result_meta` says which, so a reader is never left guessing what a row is.
        """
        path = self.directory / "result.csv"
        if not path.exists():
            raise FileNotFoundError(
                "the analysis produced no result.csv. Generated code must finish by calling "
                "beacon_ws.save_result(frame, unit_column, score_column, what) naming the column "
                "that identifies each thing scored and the column to order by; computing a "
                "result and not saving it leaves nothing for the rest of the run to verify."
            )
        result = pd.read_csv(path, dtype={"unit": str})
        if "unit" not in result.columns or "score" not in result.columns:
            raise ValueError(
                f"result.csv must carry unit and score columns; got {list(result.columns)}"
            )
        return result

    def result_meta(self) -> dict[str, Any]:
        """What the units are and what the score means, as the analysis declared them."""
        path = self.directory / "result_meta.json"
        if not path.exists():
            return {"unit_column": "unit", "score_column": "score", "what": "score"}
        try:
            return dict(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            return {"unit_column": "unit", "score_column": "score", "what": "score"}

    def read_objectives(self) -> pd.DataFrame | None:
        """The raw per-unit values on each competing objective, or ``None`` if none were given.

        ``None`` is the ordinary case and not a failure: most requests measure one thing. It is
        distinguished from an empty frame, which would mean objectives were declared and no unit
        had values on all of them -- a real problem worth reporting rather than a run that simply
        did not trade anything off.
        """
        path = self.directory / "objectives.csv"
        if not path.exists():
            return None
        try:
            return pd.read_csv(path, dtype={"unit": str})
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
            return None

    def clear_result(self) -> None:
        """Delete any result left by a previous execution. See :meth:`clear_ranking`."""
        for name in ("result.csv", "ranking.csv"):
            path = self.directory / name
            if path.exists():
                path.unlink()

