"""The tools that fetch data and look at it, for an agent that composes its own analysis.

These are deliberately separate from the tools in :mod:`beacon.agent.tools`, which serve the
framing stage: framing decides *what* a run is about and never touches data. The tools here
operate on a live :class:`~beacon.agent.workspace.Workspace` and a live
:class:`~beacon.manifest.Manifest`, so they exist only inside a run.

The important one is ``inspect``. A pipeline that hard-codes which column holds a hazard's
expected annual loss can only ever serve hazards someone wrote a branch for; an agent that can
read a layer's own field list discovers, for instance, that FEMA's National Risk Index carries
the same loss decomposition under eighteen different hazard prefixes, and binds whichever one the
request needs. The generality is in being able to look, not in the table of what was found.

Design lineage: Realises the Data Acquisition roster (stage 3) and the Spatial Processing skills
(stage 4) as tools rather than as fixed roster entries.
"""

from __future__ import annotations

import dataclasses
import keyword
import re
from typing import Any

import geopandas as gpd
import pandas as pd

from beacon import config
from beacon.agent.tools import ToolError, ToolSpec
from beacon.agent.workspace import Workspace
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.sources import registry as source_registry

#: How many distinct values ``inspect`` shows per field. Enough to tell a code from a label from
#: a dollar figure, few enough that a 500-column layer stays readable.
SAMPLE_VALUES = 3

#: Stage recorded against a question the agent itself decided to ask.
STAGE_ASK = "analyst"

#: Rows above which ``fetch`` refuses a layer unless the caller says it meant it. Set well above
#: any single county -- Harris has 1,115 census tracts and Los Angeles around 2,500 -- and well
#: below a national table, so it separates "a large county" from "no filter was applied".
#:
#: This exists because the first live agent-driven run asked for Harris County and fetched the
#: entire United States: 85,154 rows of the National Risk Index and 84,120 of the Social
#: Vulnerability Index, because the fetch carried no county filter. Nothing failed. Every tool
#: reported success, and the run would have gone on to analyse the wrong study area at 76 times
#: the intended size. Telling the agent in a prompt to filter its queries did not prevent it,
#: which is the same lesson GISclaw reports for import restrictions: a rule that matters has to
#: be enforced where the action happens, not requested where the instructions are read.
UNSCOPED_ROW_LIMIT = 10_000


def _to_frame(payload: Any) -> gpd.GeoDataFrame | pd.DataFrame:
    """Turn what a source returned into something staging can write.

    GeoJSON becomes a GeoDataFrame carrying the payload's declared EPSG; a list of attribute
    rows becomes a plain DataFrame. Anything else raises rather than being coerced: a payload
    shape this does not recognise is a source whose handling has not been thought about, and
    guessing at it would stage a layer whose contents nobody has checked.
    """
    data = payload.data
    if isinstance(data, dict) and "features" in data:
        crs = f"EPSG:{payload.epsg}" if payload.epsg else None
        return gpd.GeoDataFrame.from_features(data["features"], crs=crs)
    if isinstance(data, list):
        return pd.DataFrame(data)
    if isinstance(data, dict):
        records = {
            key: value
            for key, value in data.items()
            if isinstance(value, list) and value and all(isinstance(row, dict) for row in value)
        }
        if len(records) == 1:
            key, rows = next(iter(records.items()))
            return pd.DataFrame(rows)
        if not records:
            return pd.DataFrame([data])
        raise ToolError(
            f"{payload.source}: returned an object with more than one list of records "
            f"({', '.join(sorted(records))}), so which one holds the data is a guess. Staging "
            "either would produce a layer whose contents nobody has checked. This source needs "
            "an unwrapping rule written for it."
        )
    raise ToolError(
        f"{payload.source}: returned a payload of type {type(data).__name__}, which this tool "
        "does not know how to stage. Sources returning GeoJSON or a list of attribute rows are "
        "supported; anything else needs handling written for it rather than guessed at."
    )


def _refuse_if_count_is_unscoped(
    source: Any, manifest: Manifest, params: dict[str, Any], *, allowed: bool
) -> None:
    """Ask the service how many records match, and refuse before downloading any of them.

    The row check after staging catches an unscoped fetch, but only once the whole payload is
    already in memory. Watching that happen live is what motivated this: an unfiltered national
    query climbed past three gigabytes of resident memory over several minutes before there was
    anything for the later check to reject. The download, the wait and the memory had all been
    spent by then; only the disk write was saved.

    ArcGIS feature services answer ``returnCountOnly`` in one small request, which the source
    layer already supports (``count_only=True``). Asking first turns a multi-minute mistake into
    a sub-second one.

    A source that cannot answer a count, or a count request that fails for any reason, falls
    through silently to the post-fetch check. This is a cheap early exit, not the guarantee --
    degrading to the slower check is correct, and refusing to fetch because a count could not be
    taken would block sources that have no count endpoint at all.
    """
    if allowed or not hasattr(source, "fetch_all"):
        return
    try:
        probe = source.fetch(manifest, **{**params, "count_only": True})
    except Exception:  # noqa: BLE001 -- a count is an optimisation; failing it is not fatal
        return
    if probe is None or probe.n_records is None:
        return
    if probe.n_records > UNSCOPED_ROW_LIMIT:
        raise ToolError(
            f"{source.name}: {probe.n_records:,} records match this query, above the "
            f"{UNSCOPED_ROW_LIMIT:,}-row limit for an unscoped fetch. Nothing was downloaded. "
            "A county has on the order of a thousand census tracts, so a match this large "
            "almost always means no geographic filter was applied and the whole national table "
            f"would come back. Call describe_source for this source's filter parameter -- "
            f"{_filter_hint(params)}. If a result this large is genuinely intended, call again "
            "with allow_unscoped set to true."
        )


def _filter_hint(params: dict[str, Any]) -> str:
    """Say what was actually sent, so the agent can see the gap rather than infer it.

    An error that only says "apply a filter" leaves the agent to guess whether its filter was
    missing, misspelled or simply ineffective. Naming the parameters it did send turns that into
    a comparison it can make directly.
    """
    if not params:
        return "this fetch sent no parameters at all"
    return f"this fetch sent: {', '.join(sorted(params))}"


def _reject_unknown_params(name: str, cls: type, params: dict[str, Any]) -> None:
    """Refuse a parameter this source's own ``PARAMETERS`` contract does not declare.

    This is the other half of the failure a live agent run actually hit: even once a source
    tells the truth about what it accepts (see ``ArcGISFeatureSource.PARAMETERS``), nothing
    previously stopped the caller from sending a plausible-looking key the source does not
    read. ``state_fips``, ``county_fips``, and a nested ``manifest`` object were each tried in
    turn against ``fema_nri_tract`` and each was accepted here and then silently dropped by
    ``ArcGISFeatureSource.build_request``, which reads only the keys it knows -- so every one
    of those four attempts ran unfiltered against the whole national table. Rejecting an
    unknown key before any request is built turns that silent no-op into a loud one, at the
    point where the agent can still act on it.

    A source with no contract to check against is left exactly as before: every key passes
    through unvalidated, because this tool has nothing to adjudicate against and guessing a
    contract would be exactly the mistake this function exists to stop making.

    That is now one source rather than the six it was written for. Every registered source
    declares ``PARAMETERS``; ``nhc_active_storms`` is the only one still unenforced, and only
    because it genuinely takes no parameters and so declares an empty mapping, which is falsy
    and reaches the same ``if not declared`` guard as a missing attribute. The two cases are
    indistinguishable here -- as they are in ``beacon.agent.tools._source_parameters`` -- so a
    source that loses its declaration would silently fall back to passing everything through
    rather than failing. ``tests/test_sources.py`` checks each declaration directly for that
    reason, instead of inferring it from this function's behaviour.
    """
    declared = getattr(cls, "PARAMETERS", None)
    if not declared:
        return
    unknown = sorted(k for k in params if k not in declared)
    if not unknown:
        return
    accepted = ", ".join(sorted(declared))
    example = getattr(cls, "COUNTY_FILTER_EXAMPLE", None)
    example_clause = f" This source's county filter example: {example}." if example else ""
    raise ToolError(
        f"{name}: parameter(s) {', '.join(unknown)} are not accepted by this source and would "
        f"be silently ignored rather than applied. Call describe_source for the exact "
        f"contract; this source accepts: {accepted}. A county-scale query almost always "
        f"belongs in 'where', an ArcGIS SQL WHERE clause, not in a field named after the "
        f"county FIPS parts themselves.{example_clause}"
    )


_COUNTY_FIELD_WORDS = ("STCOFIPS", "COUNTYFIPS", "COUNTY", "STCNTY", "CNTY", "FIPS", "GEOID")


def _region_bbox(workspace: Workspace) -> tuple[float, float, float, float] | None:
    """The bounding box of the staged boundary layer, or of any staged geometry, or None."""
    try:
        staged = dict(workspace.layers)
    except Exception:  # noqa: BLE001
        return None
    ordered = sorted(staged.items(), key=lambda kv: 0 if getattr(kv[1], "role", "") == "boundary" else 1)
    for _name, spec in ordered:
        if str(getattr(spec, "format", "")) != "geoparquet":
            continue
        try:
            import geopandas as _gpd

            frame = _gpd.read_parquet(getattr(spec, "path"))
            if frame.crs is not None and frame.crs.to_epsg() != 4326:
                frame = frame.to_crs(4326)
            minx, miny, maxx, maxy = (float(v) for v in frame.total_bounds)
            return (minx, miny, maxx, maxy)
        except Exception:  # noqa: BLE001
            continue
    return None


def _scope_by_region_if_needed(cls: type, params: dict[str, Any], workspace: Workspace, manifest: Manifest) -> dict[str, Any]:
    """Give a bbox-scoped source the resolved region's box when the caller filtered by a field.

    Some services have no county field at all (FEMA's flood zones are one), and say so by
    declaring no county filter example. An agent still writes ``STCOFIPS='48201'`` for them
    -- three live runs did, and every such query came back as a 400 -- because a county
    filter is what every other source taught it. The staged boundary layer already knows
    where the county is, so the query is scoped by its bounding box instead and the field
    filter that could not have worked is dropped, with a note saying so.
    """
    if getattr(cls, "COUNTY_FILTER_EXAMPLE", "__unset__") is not None:
        return params
    if params.get("bbox") is not None or params.get("count_only"):
        return params
    where = str(params.get("where") or "")
    names_a_county_field = any(word in where.upper() for word in _COUNTY_FIELD_WORDS)
    if not names_a_county_field and where.strip() not in ("", "1=1"):
        return params
    bbox = _region_bbox(workspace)
    if bbox is None:
        return params
    scoped = dict(params)
    scoped["bbox"] = bbox
    if names_a_county_field:
        scoped.pop("where", None)
        manifest.note(
            f"fetch: {getattr(cls, 'name', cls.__name__)} has no county field, so the filter "
            f"{where!r} was dropped and the query scoped by the resolved region's bounding box "
            f"{tuple(round(v, 4) for v in bbox)} instead"
        )
    else:
        manifest.note(
            f"fetch: {getattr(cls, 'name', cls.__name__)} is scoped by bounding box; the "
            f"resolved region's box {tuple(round(v, 4) for v in bbox)} was supplied"
        )
    return scoped


def make_fetch_tool(workspace: Workspace, manifest: Manifest) -> ToolSpec:
    """Build the ``fetch`` tool: acquire one registered source and stage it for analysis.

    Parameters are otherwise passed through to the source unchanged, because each source
    declares its own -- ``describe_source`` is how the agent learns which. Passing them
    through rather than normalising here is what keeps a new source usable the day it is
    registered, with no change to this tool. "Otherwise" carries real weight: a source that
    declares :data:`~beacon.sources.base.ArcGISFeatureSource.PARAMETERS` has every key checked
    against it first, by :func:`_reject_unknown_params`, and a key outside that contract is
    rejected rather than passed through -- see that function's docstring for the live run that
    made silent pass-through the wrong default for a source that documents its own contract.

    Paging is used wherever the source supports it. Only ``ArcGISFeatureSource`` subclasses
    carry ``fetch_all``; six of the registered sources -- a raster endpoint, an earthquake
    catalogue, an ACS table among them -- are plain :class:`~beacon.sources.base.Source`
    implementations with a single ``fetch``. Calling ``fetch_all`` unconditionally would break
    every one of those, including the very sources a hazard other than flood needs, so this
    dispatches on what the source actually has and reports which it used. An unpaged request
    that overflows a service's record limit raises inside the source rather than truncating
    silently, which is what makes the non-paged path safe to take.
    """

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        name = tool_input.get("source")
        if not isinstance(name, str) or not name.strip():
            raise ToolError("fetch requires a non-empty 'source' string.")

        registered = source_registry.registered()
        cls = registered.get(name)
        if cls is None:
            known = ", ".join(sorted(registered)) or "none registered"
            raise ToolError(
                f"no source named {name!r} is registered (registered: {known}); call "
                "list_sources for the exact names rather than guessing one."
            )

        params = tool_input.get("params") or {}
        if not isinstance(params, dict):
            raise ToolError("fetch's 'params' must be an object of parameter name to value.")
        _reject_unknown_params(name, cls, params)

        stage_as = tool_input.get("stage_as") or name
        source = cls(cache_dir=config.cache_dir(), cache_max_age=config.cache_max_age())
        allowed = bool(tool_input.get("allow_unscoped"))
        params = _scope_by_region_if_needed(cls, params, workspace, manifest)
        _refuse_if_count_is_unscoped(source, manifest, params, allowed=allowed)

        paged = hasattr(source, "fetch_all")
        acquire = source.fetch_all if paged else source.fetch
        try:
            payload = acquire(manifest, **params)
        except TypeError as exc:
            raise ToolError(
                f"{name}: those parameters do not match what this source accepts ({exc}). "
                "Call describe_source to see its parameters before retrying."
            ) from exc
        except Exception as exc:  # noqa: BLE001 -- the agent needs the reason, whatever it is
            raise ToolError(f"{name}: acquisition failed: {type(exc).__name__}: {exc}") from exc

        if payload is None:
            detail = next(
                (f.error for f in reversed(manifest.fetches) if f.source == name and not f.ok),
                None,
            )
            raise ToolError(
                f"{name}: acquisition returned no payload. Last recorded error: "
                f"{detail or 'unknown'}. The manifest has recorded the failed attempt."
            )

        frame = _to_frame(payload)

        if len(frame) > UNSCOPED_ROW_LIMIT and not allowed:
            raise ToolError(
                f"{name}: returned {len(frame):,} rows, above the {UNSCOPED_ROW_LIMIT:,}-row "
                "limit for an unscoped fetch, and nothing has been staged. A county has on the "
                "order of a thousand census tracts, so a result this size almost always means "
                "no geographic filter was applied and the whole national table came back. Call "
                "describe_source to find this source's filter parameter and pass it in 'params' "
                f"-- {_filter_hint(params)}. If you genuinely intend a result this large, call "
                "again with allow_unscoped set to true."
            )

        layer = workspace.stage(stage_as, frame, source=name)

        # The source arrived, so earlier failed attempts against it are marked recovered. A
        # source that answers on a retry is a source that arrived, and without this the critic
        # reports "required source did not arrive" over a ranking computed from that source's
        # own columns. The failures stay in the fetch table -- they no longer block completion,
        # and they are still there to read.
        recovered = manifest.mark_recovered(name)
        if recovered:
            manifest.note(
                f"fetch: {name} arrived after {recovered} failed attempt(s); "
                "those attempts are marked recovered and stay in the record."
            )

        return {
            "staged_as": layer.name,
            "rows": layer.rows,
            "format": layer.format,
            "epsg": layer.epsg,
            "field_count": len(layer.fields),
            "paged": paged,
            "note": (
                f"Staged. Generated code reaches it with beacon_ws.load({layer.name!r}). "
                f"This layer has {len(layer.fields)} fields; call inspect to see them rather "
                "than assuming which column holds what you need."
            ),
        }

    return ToolSpec(
        name="fetch",
        description=(
            "Fetch one registered data source and stage it in the workspace for analysis. "
            "Arguments: 'source' (a registry name from list_sources), optional 'params' (an "
            "object of that source's own parameters -- call describe_source first to see what "
            "it takes; a county-level source usually needs a filter naming the county), and "
            "optional 'stage_as' to name the staged layer (defaults to the source name). "
            "Returns how many rows and fields were staged, and whether the fetch was paged. "
            "It does not tell you what the fields are: call inspect for that. Sources that "
            "support paging are fetched completely rather than truncated; the rest raise if a "
            "single response would overflow, so neither path returns a partial layer quietly. "
            "A county-scale source almost always needs a filter in 'params' naming the county: "
            "without one these services return the entire national table, which is refused. "
            "A source that declares its own parameter contract rejects any 'params' key "
            "outside it rather than accepting and silently ignoring it -- the rejection names "
            "what is actually accepted, so call describe_source rather than guessing a key."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Registry name from list_sources."},
                "params": {
                    "type": "object",
                    "description": "The source's own parameters; see describe_source.",
                },
                "stage_as": {
                    "type": "string",
                    "description": "Name to stage the layer under. Defaults to the source name.",
                },
                "allow_unscoped": {
                    "type": "boolean",
                    "description": (
                        "Permit a result larger than the unscoped-fetch limit. Only set this "
                        "when a very large layer is genuinely what the analysis needs; the "
                        "limit exists because an unfiltered county query returns the whole "
                        "country and nothing about that failure is otherwise visible."
                    ),
                },
            },
            "required": ["source"],
        },
        handler=handler,
    )


def make_inspect_tool(workspace: Workspace) -> ToolSpec:
    """Build the ``inspect`` tool: what is actually in a staged layer.

    This is how the agent prepares for a hazard nobody wrote code for. ``pattern`` filters the
    field list by a regular expression, which is what makes a wide layer usable: FEMA's National
    Risk Index carries several hundred columns, and the agent that needs wildfire loss finds it
    by inspecting for ``WFIR.*EAL`` rather than by being handed a table of prefixes.

    Sample values are included because a field name alone does not say whether a column holds a
    dollar figure, a score, a percentile or a categorical rating -- a distinction the analysis
    has already had to make for the National Risk Index, where averaging the wrong one produces
    a plausible number rather than an error.
    """

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        name = tool_input.get("layer")
        if not isinstance(name, str) or not name.strip():
            raise ToolError("inspect requires a non-empty 'layer' string.")

        staged = workspace.layers
        layer = staged.get(name)
        if layer is None:
            known = ", ".join(sorted(staged)) or "nothing staged yet"
            raise ToolError(
                f"no layer named {name!r} is staged (staged: {known}); fetch it first."
            )

        fields = layer.fields
        pattern = tool_input.get("pattern")
        if pattern:
            if not isinstance(pattern, str):
                raise ToolError("inspect's 'pattern' must be a regular-expression string.")
            try:
                matcher = re.compile(pattern, re.IGNORECASE)
            except re.error as exc:
                raise ToolError(f"'pattern' is not a valid regular expression: {exc}") from exc
            matched = [f for f in fields if matcher.search(f)]
        else:
            matched = list(fields)

        if layer.format == "parquet":
            frame: pd.DataFrame = pd.read_parquet(layer.path)
        elif layer.format == "geoparquet":
            frame = gpd.read_parquet(layer.path)
        else:
            frame = gpd.read_file(layer.path)

        samples: dict[str, list[Any]] = {}
        for field in matched:
            if field == "geometry" or field not in frame.columns:
                continue
            values = frame[field].dropna().unique()[:SAMPLE_VALUES]
            samples[field] = [v.item() if hasattr(v, "item") else v for v in values]

        geometry_types = None
        if isinstance(frame, gpd.GeoDataFrame) and "geometry" in frame.columns:
            geometry_types = sorted({str(t) for t in frame.geom_type.dropna().unique()})

        return {
            "layer": layer.name,
            "rows": layer.rows,
            "epsg": layer.epsg,
            "geometry_types": geometry_types,
            "source": layer.source,
            "field_count": len(fields),
            "matched_field_count": len(matched),
            "fields": matched,
            "sample_values": samples,
            "pattern": pattern,
        }

    return ToolSpec(
        name="inspect",
        description=(
            "Look at a staged layer: its row count, CRS, geometry types, field names and a few "
            "sample values per field. Arguments: 'layer' (a name fetch staged) and optional "
            "'pattern', a regular expression that filters the field list -- use it on wide "
            "layers rather than reading several hundred column names. Use this to find which "
            "column actually holds what you need instead of assuming a name: a field name does "
            "not distinguish a dollar figure from a score, a percentile or a rating, and "
            "averaging the wrong one produces a plausible number rather than an error."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "layer": {"type": "string", "description": "A staged layer name."},
                "pattern": {
                    "type": "string",
                    "description": "Regular expression filtering the field list, e.g. 'EAL'.",
                },
            },
            "required": ["layer"],
        },
        handler=handler,
    )


#: The three kinds of gap that justify stopping to ask, from the framing design. The trigger is
#: the *type* of the gap, never the model's confidence: Su & Cardie (arXiv:2605.25284) find that
#: models recognise ambiguity when asked to judge it and still default to answering, and that
#: retrieved context widens the gap by making them more answerable and less likely to ask. This
#: pipeline is retrieval-heavy, so a confidence trigger would fail exactly where it is needed.
GAP_KINDS: dict[str, str] = {
    "contradictory": (
        "two stated requirements cannot both hold. There is no defensible default, so "
        "proceeding silently is the one option that is always wrong."
    ),
    "ambiguous": (
        "the request supports more than one reading and the readings give different answers."
    ),
    "value_laden": (
        "the alternatives encode different positions about what matters. No measurement "
        "settles it."
    ),
}


@dataclasses.dataclass
class AskState:
    """What ``ask_person`` remembers between calls: what a person has been asked and answered,
    and the answers in their own words that are still waiting to be bound.

    Held outside the tool so a run that is continued from a saved point (see
    :mod:`beacon.agent.fork`) can put it back: a tool that forgot would ask a person the same
    decision twice, and would not know an answer was waiting.
    """

    answered: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    #: Choice name -> the question as asked, its options, and the person's words.
    pending: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"answered": list(self.answered), "pending": dict(self.pending)}

    def restore(self, data: dict[str, Any]) -> None:
        """Replace the contents in place, so the tool holding this object sees them."""
        self.answered[:] = [dict(entry) for entry in data.get("answered") or []]
        self.pending.clear()
        self.pending.update({str(k): dict(v) for k, v in dict(data.get("pending") or {}).items()})


def make_ask_person_tool(
    manifest: Manifest,
    *,
    answerer: Any = None,
    preflight: Any = None,
    ask_state: AskState | None = None,
) -> ToolSpec:
    """Build the ``ask_person`` tool: stop and put a question to a human, mid-run.

    This is how the agent raises the checkpoints that arise before anything has been measured --
    a contradiction in the request, or a definition the request leaves under-determined. The
    gate cannot raise those: it routes recorded choices by their measured effect, and at framing
    time nothing has been measured yet.

    Three constraints, each from the framing design's own sources:

    * **The trigger is the gap's type, not the model's confidence** (see :data:`GAP_KINDS`).
    * **The question is posed as a comparison, not an open question.** At least two concrete
      options are required. Chakraborty et al. (arXiv:2504.03744) find comparative presentation
      speeds convergence on a preference; an open question hands a person the analyst's job.
    * **The agent's own proposal is recorded beside whatever the person says.** Storing only the
      final answer makes the agent's own accuracy impossible to compute afterwards.
    * **Only a value-laden choice is asked.** Every question names the recorded choice it
      decides. A choice recorded as technical is varied by the sweep and its effect measured,
      and one recorded as a rule is settled by the standard it cites, so a question about
      either is refused and the refusal is noted. A name with no recorded choice behind it is
      recorded as value-laden by the ask itself.

    ``answerer`` is a callable taking the question dict and returning the chosen option, or
    ``None`` when no person is reachable. With no answerer the question is still recorded and
    the agent's own recommendation stands, marked as having been nobody's decision -- a batch
    run that blocked forever on an unanswerable question would be worse than one that proceeds
    and says plainly that it was never asked. An answerer that is not a person carries an
    ``answered_by`` label (a batch run's answerer is ``batch-default``); what it picks is bound
    like any answer but recorded as a default under that label, never as a person's choice.

    **A person's own words are never left behind the recommendation.** An answer that is not one
    of the options is kept as they said it and handed to the agent, which must bind it: ask again
    with the same name and ``bind_answer_to``, naming the offered option their words mean or a new
    alternative that carries them. Until it does, the choice is recorded as waiting, no code runs
    (the preflight refuses), and the recommendation is not what the analysis may use. Once bound,
    the person's words stay on the choice beside the value, and the report shows both.
    """

    # What has already been put to a person on this run, so the same decision is not asked
    # twice. A person who is asked a question they have answered stops reading the next one.
    state = ask_state if ask_state is not None else AskState()
    answered = state.answered

    def bind_words(tool_input: dict[str, Any], bind_to: Any) -> dict[str, Any]:
        """Bind a person's own words, already recorded, to an alternative. Nobody is asked."""
        requested = str(tool_input.get("name") or "").strip()
        cleaned = _clean_name(requested)
        recorded = _recorded_choice(manifest, requested, cleaned)
        key = next((k for k in (recorded.name if recorded else None, cleaned) if k in state.pending), None)
        if key is None:
            waiting_names = ", ".join(repr(k) for k in state.pending) or "none"
            raise ToolError(
                f"no answer is waiting to be bound under {requested!r} (waiting: {waiting_names}). "
                "'bind_answer_to' binds what a person said in their own words after ask_person "
                "reported it could not be used as an option; it is not a way to answer for them."
            )
        waiting = state.pending[key]
        options = list(waiting["options"])
        if isinstance(bind_to, str):
            bind_to = bind_to.strip()
        if bind_to is None or bind_to == "":
            raise ToolError("'bind_answer_to' must name an offered option or give a new alternative.")
        resolved = _named_option(bind_to, options)
        value, how = (resolved, "option") if resolved is not None else (bind_to, "new")
        before = recorded or next((c for c in manifest.choices if c.name == key), None)
        manifest.record_choice(
            Choice(
                stage=before.stage if before is not None else STAGE_ASK,
                name=key,
                taken=value,
                alternatives=[o for o in options if o != value],
                kind=ChoiceKind.VALUE,
                settled_by=Settlement.HUMAN,
                rationale=waiting["rationale"],
                question=waiting["question"],
                said=waiting["said"],
                binding=how,
            )
        )
        state.pending.pop(key)
        if preflight is not None:
            getattr(preflight, "unbound", {}).pop(key, None)
        manifest.note(
            f"ask_person: {waiting['said']!r} was bound to "
            + (f"the offered option {value!r}" if how == "option" else f"a new alternative, {value!r}")
            + f" for {key!r}; the person's words stay beside it."
        )
        bind_line = f"{key} = beacon_ws.choice({key!r}, {value!r})"
        result = {
            "answer": value,
            "answered_by": "human",
            "said": waiting["said"],
            "bound_as": how,
            "choice_name": key,
            "bind_with": bind_line,
            "asked_again": False,
            "note": (
                f"Bound. The person said {waiting['said']!r}; it is recorded beside "
                f"{value!r}, as "
                + ("one of the options you offered" if how == "option" else "a new alternative")
                + f". Read it in your code with: {bind_line}. "
                + (
                    "Your code must branch on this exact value and do what the person said; "
                    "every alternative will be run."
                    if how == "new"
                    else "Compare the whole value, never a substring."
                )
            ),
        }
        answered.append(
            {"question": waiting["question"], "options": [*options, *([value] if how == "new" else [])],
             "result": result}
        )
        return result

    def tick(question: str, also_settles: Any) -> None:
        """Mark the declared questions this ask answers, so run_code stops waiting for them."""
        if preflight is None:
            return
        # Mark the matching declared question answered, by loose match: the agent rarely
        # repeats its own wording verbatim, and refusing to proceed over a rephrasing would
        # be enforcing punctuation rather than the thing that matters.
        for declared in list(getattr(preflight, "open_questions", [])):
            if declared in preflight.asked:
                continue
            if _looks_like(declared, question):
                preflight.asked.add(declared)
                break
        # No blind fallback. This used to mark the first unasked declared question whenever
        # nothing matched, which quietly assigned one topic's answer to another's slot -- and
        # once a slot was consumed by the wrong question, the right one could never tick it,
        # because the loop above skips anything already asked. A run spent ten turns asking
        # two declared questions that stayed outstanding however they were worded, including
        # verbatim. Leaving them outstanding is recoverable: the gate names exactly which,
        # and `also_settles` exists for an answer that covers more than one.

        # One answer can settle more than one declared question. Without this the gate makes
        # the agent ask the rest anyway: a live run answered "weight the loss by hospital bed
        # capacity" and was then made to ask "should bed capacity factor into the ranking?",
        # which its own narration called out as already answered. The person is asked twice,
        # and the same decision lands in the record twice.
        for other in [str(x) for x in (also_settles or [])]:
            for declared in list(getattr(preflight, "open_questions", [])):
                if declared in preflight.asked:
                    continue
                if _looks_like(declared, other) or other in declared:
                    preflight.asked.add(declared)
                    manifest.note(
                        f"ask_person: {declared!r} was settled by the answer to "
                        f"{question!r}, so it was not asked separately."
                    )
                    break

    def mark_refused(question: str) -> str | None:
        """Mark the declared question a refused ask was about, so it stops blocking run_code."""
        if preflight is None:
            return None
        refused = getattr(preflight, "refused", None)
        if refused is None:
            return None
        for declared in list(getattr(preflight, "open_questions", [])):
            if declared in preflight.asked or declared in refused:
                continue
            if _looks_like(declared, question):
                refused.add(declared)
                manifest.note(
                    f"preflight: {declared!r} was refused as a question for a person, so it no "
                    "longer blocks run_code."
                )
                return declared
        return None

    def refuse(question: str, choice: Choice, asked_as: str) -> ToolError:
        """Note a refused ask, unblock the declared question it was, and say how to go on."""
        if choice.name == asked_as:
            because = f"it is recorded as a {choice.kind.value} choice"
        else:
            because = f"its options are those of {choice.name!r}, a {choice.kind.value} choice"
        manifest.note(
            f"ask_person: refused {question!r}, about {asked_as!r}, because {because}; "
            "nobody was asked."
        )
        declared = mark_refused(question)
        return ToolError(_not_asked(choice, asked_as=asked_as, declared=declared))

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        bind_to = tool_input.get("bind_answer_to")
        if bind_to is not None:
            return bind_words(tool_input, bind_to)
        question = tool_input.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ToolError("ask_person requires a non-empty 'question' in plain language.")

        options = tool_input.get("options")
        if not isinstance(options, list) or len(options) < 2:
            raise ToolError(
                "ask_person requires at least two concrete 'options' to choose between. A "
                "question with one option is not a question, and an open question hands the "
                "analyst's job back to the person being asked."
            )

        recommended = tool_input.get("recommended")
        if recommended not in options:
            raise ToolError(
                f"'recommended' must be one of the options offered; got {recommended!r} which "
                f"is not among {options!r}. Say which one you would pick and why -- what a "
                "person is told you would have done is part of the record."
            )

        requested = str(tool_input.get("name") or "").strip()
        choice_name = _clean_name(requested)
        if not choice_name:
            raise ToolError(
                "ask_person requires 'name': the recorded choice this question decides, as the "
                f"variable your code binds it to (for example 'risk_metric'); got {requested!r}. "
                "The answer is recorded under that name and the analysis reads it back through "
                "beacon_ws.choice."
            )
        recorded = _recorded_choice(manifest, requested, choice_name)
        if recorded is not None:
            choice_name = recorded.name
            if recorded.kind is not ChoiceKind.VALUE:
                raise refuse(question, recorded, choice_name)
        if choice_name in state.pending:
            # Asking again would replace their words with an answer to a question they have
            # already answered, and the first answer is the one that is waiting.
            raise ToolError(
                f"A person already answered {choice_name!r} in their own words: "
                f"{state.pending[choice_name]['said']!r}. Nobody is asked again. Bind it: call "
                f"ask_person with name {choice_name!r} and 'bind_answer_to' set to the offered "
                "option their words mean, or to a new alternative that carries what they said."
            )
        # The same decision under another name: options that are exactly a technical or rule
        # choice's values ask a person to settle what the run measures or a standard settles.
        clash = _same_options(manifest, options, choice_name)
        if clash is not None:
            raise refuse(question, clash, choice_name)

        # Same question, same options: the same decision, and it already has an answer. Both
        # halves are required. A reworded question with different options is a different
        # decision, and suppressing it would silently deny a person a say -- worse than a
        # duplicate. So a rephrasing is caught and a genuine second question is not.
        for previous in answered:
            if set(previous["options"]) != set(options):
                continue
            if not _looks_like(previous["question"], question):
                continue
            manifest.note(
                f"ask_person: {question!r} repeats a decision already answered "
                f"({previous['question']!r} -> {previous['result']['answer']!r}); "
                "the earlier answer stands and nobody was asked again."
            )
            repeat = dict(previous["result"])
            repeat["note"] = (
                f"You already asked this and it was answered {repeat['answer']!r}. Nobody was "
                f"asked again. Bind the existing choice: {repeat['bind_with']}"
            )
            repeat["asked_again"] = False
            return repeat

        if recorded is not None and recorded.settled_by is Settlement.HUMAN:
            # A person already decided this. Asking again spends their attention on a
            # question they have answered, and a second answer would replace the first.
            manifest.note(
                f"ask_person: {question!r} is about {choice_name!r}, which a person already "
                f"answered ({recorded.taken!r}); it was not re-asked."
            )
            tick(question, tool_input.get("also_settles"))
            bind = f"{choice_name} = beacon_ws.choice({choice_name!r}, {recorded.taken!r})"
            return {
                "answer": recorded.taken,
                "answered_by": "human",
                "said": recorded.said,
                "choice_name": choice_name,
                "bind_with": bind,
                "asked_again": False,
                "note": (
                    f"A person already answered this: {recorded.taken!r}. Nobody was asked "
                    f"again. Read it in your code with: {bind}"
                ),
            }

        gap_kind = tool_input.get("gap_kind")
        if gap_kind not in GAP_KINDS:
            raise ToolError(
                f"'gap_kind' must be one of {', '.join(sorted(GAP_KINDS))}; got "
                f"{gap_kind!r}. Ask because of what kind of gap this is, not because you feel "
                "unsure: a confidence trigger fails in exactly the retrieval-heavy setting "
                "the analysis runs in."
            )

        why = tool_input.get("why") or ""
        payload = {
            "name": choice_name,
            "question": question,
            "options": options,
            "recommended": recommended,
            "gap_kind": gap_kind,
            "why": why,
        }

        tick(question, tool_input.get("also_settles"))

        answer = None
        # An answerer that is not a person says so with an ``answered_by`` label, and what it
        # picks is recorded as a default under that label rather than as a person's answer.
        automatic = str(getattr(answerer, "answered_by", "") or "").strip()
        if answerer is not None:
            try:
                answer = answerer(payload)
            except Exception as exc:  # noqa: BLE001 -- an unreachable person is not a crash
                manifest.note(f"ask_person: could not reach a person: {exc}"[:300])

        # What they typed, mapped onto an option where it plainly is one. Before this, an answer
        # that was not a byte-for-byte match was dropped and the recommendation stood, so a
        # person who typed "2" was recorded as never having answered.
        resolved = resolve_answer(answer, options)
        said = ""
        if resolved is not None and automatic:
            settled_by, taken = Settlement.DEFAULT, resolved
        elif resolved is not None:
            settled_by, taken = Settlement.HUMAN, resolved
        else:
            settled_by, taken = Settlement.DEFAULT, recommended
            if answer is not None and str(answer).strip():
                # They answered something the run cannot bind. Their words are kept and handed
                # back to the agent, which is the party that can turn a sentence into a value;
                # the settlement stays DEFAULT because their view has not been applied yet, so
                # the gate is right to raise this again.
                said = str(answer).strip()
                manifest.note(
                    f"ask_person: a person answered {said!r}, which is not one of the options "
                    f"offered, so it could not be used as a value. The agent is to bind it; "
                    f"{taken!r}, the recommendation, is held in its place until it does."
                )
        chose_for_nobody = bool(automatic) and resolved is not None
        # What a recorded value choice held before the person's options replace it, so the
        # record keeps both.
        before = (
            {str(v) for v in [recorded.taken, *recorded.alternatives]} if recorded else set()
        )
        if recorded is not None and before != {str(o) for o in options}:
            manifest.note(
                f"ask_person: {choice_name!r} was recorded as {recorded.taken!r} with "
                f"alternatives {recorded.alternatives!r}; it is now recorded with the options the "
                f"person saw, {options!r}."
            )
        # Recorded under the agent's own name, which is the one its code binds. A name derived
        # from the question drifts from the name in the code: the answer was recorded as
        # `asked_which_measure_of_earthquake_risk`, the code bound `risk_metric`, and the
        # binding gate then refused a recorded choice nothing had read. The agent's recovery
        # was to delete choices to satisfy the gate, which is the opposite of the point.
        manifest.record_choice(
            Choice(
                stage=recorded.stage if recorded is not None else STAGE_ASK,
                name=choice_name,
                taken=taken,
                alternatives=[o for o in options if o != taken],
                kind=ChoiceKind.VALUE,
                settled_by=settled_by,
                rationale=f"{question} [{gap_kind}] {why}".strip(),
                # The words a person actually saw, kept as themselves rather than only inside
                # the rationale. Without this a report can only render the slugged name --
                # "asked_how_should_earthquake_risk_be" -- to describe a decision a person made.
                question=question,
                said=said,
                answered_by=automatic if chose_for_nobody else "",
                binding="pending" if said else "",
            )
        )
        if settled_by is Settlement.HUMAN:
            how = "a person chose this"
        elif chose_for_nobody:
            how = f"answered by {automatic}; nobody was asked"
        elif said:
            how = "a person answered in their own words; waiting to be bound"
        else:
            how = "nobody was asked; the agent proposed it"
        manifest.note(f"ask_person [{gap_kind}] {choice_name}: {question} -> {taken!r} ({how})")
        if settled_by is Settlement.HUMAN:
            who = "A person chose this."
        elif chose_for_nobody:
            who = (
                f"No person was asked: {automatic} chose {taken!r} on their behalf, and the run "
                "records it as a default, not as a person's answer."
            )
        elif said:
            who = (
                f"A person answered in their own words: {said!r}. That is not one of the options "
                "you offered, so it is not yet a value your analysis can read, and your "
                "recommendation does NOT stand in its place. No code runs until you bind their "
                "words: call ask_person again with the same 'name' and 'bind_answer_to' set to "
                "the offered option their words mean (exactly as offered) or, if none of them "
                "says what they said, to a new alternative -- a value your code can branch on "
                "that carries what they asked for. Nobody is asked again. Their words are the "
                "requirement, not your original list."
            )
        else:
            who = (
                "No person was reachable, so your own recommendation stands and the run says so."
            )
        if said:
            # Not an answer yet. The recommendation is held in the record only because a choice
            # must hold some value; the result does not offer it, and nothing may compute on it.
            state.pending[choice_name] = {
                "question": question, "options": list(options), "recommended": recommended,
                "gap_kind": gap_kind, "why": why, "said": said,
                "stage": recorded.stage if recorded is not None else STAGE_ASK,
                "rationale": f"{question} [{gap_kind}] {why}".strip(),
            }
            if preflight is not None and hasattr(preflight, "unbound"):
                preflight.unbound[choice_name] = said
            return {
                "answer": None,
                "answered_by": "unmatched",
                "said": said,
                "choice_name": choice_name,
                "needs_binding": True,
                "note": who,
            }
        result = {
            "answer": taken,
            "answered_by": (
                "human"
                if settled_by is Settlement.HUMAN
                else automatic if chose_for_nobody else ("unmatched" if said else "nobody")
            ),
            "said": said,
            "choice_name": choice_name,
            "bind_with": f"{choice_name} = beacon_ws.choice({choice_name!r}, {taken!r})",
            "note": (
                f"Recorded as choice {choice_name!r}. {who} Read it in your code with the line "
                f"in 'bind_with' and use that variable. Do not hard-code {taken!r} -- a "
                "hard-coded answer cannot be varied, so the run cannot show what the other "
                "options would have done.\n\nCompare the whole value, never a substring: "
                "`if x == OPTION_A:`, not `if 'frequency' in x.lower():`. Options often share "
                "words, and a substring test can send both down the same branch."
            ),
        }
        answered.append({"question": question, "options": list(options), "result": result})
        return result

    kinds = "; ".join(f"{k}: {v}" for k, v in GAP_KINDS.items())
    return ToolSpec(
        name="ask_person",
        description=(
            "Stop and put a question to a person, before you commit to something the request "
            "does not settle. Use it when the request contradicts itself, when it supports two "
            "readings that give different answers, or when the choice is about what matters "
            "rather than what is true. Do NOT use it because you feel uncertain -- ask because "
            f"of what kind of gap this is. The kinds are: {kinds} "
            "Give at least two concrete options and say which you would pick: a person is much "
            "faster at choosing between stated alternatives than at answering an open question, "
            "and what you would have done is part of the record either way. If nobody is "
            "reachable your recommendation stands and the run reports that nobody was asked. "
            "Name the recorded choice the question decides. Only value-laden choices are asked: "
            "a choice recorded as technical is measured by the run, and one recorded as a rule "
            "is settled by its standard, so a question about either is refused. A name not "
            "recorded yet is recorded as value-laden by the ask."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The question, in plain language a non-specialist reads.",
                },
                "name": {
                    "type": "string",
                    "description": (
                        "The recorded choice this question decides: the variable name your "
                        "analysis code binds the answer to, e.g. 'risk_metric'. The answer is "
                        "recorded under it and the code reads it with beacon_ws.choice(). A "
                        "choice recorded as technical or rule is refused; a name not recorded "
                        "yet is recorded as a value-laden choice."
                    ),
                },
                "options": {
                    "type": "array",
                    "description": "At least two concrete options to choose between.",
                },
                "recommended": {
                    "type": "string",
                    "description": "Which option you would pick. Must be one of the options.",
                },
                "gap_kind": {
                    "type": "string",
                    "enum": sorted(GAP_KINDS),
                    "description": "Why this needs a person: the kind of gap, not your confidence.",
                },
                "why": {
                    "type": "string",
                    "description": "One sentence on what turns on the answer.",
                },
                "bind_answer_to": {
                    "description": (
                        "Only after the result said a person answered in their own words: the "
                        "offered option, exactly as offered, that their words mean, or a new "
                        "alternative -- a value your code can branch on -- that carries what "
                        "they said. Nobody is asked; their words stay on the record beside it."
                    ),
                },
                "also_settles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Other questions you declared that this same answer settles, so you do "
                        "not have to ask them separately. Use this when an answer decides more "
                        "than one of them -- 'weight the loss by bed capacity' also settles "
                        "'should bed capacity factor in'. Asking a person something they have "
                        "just answered is how people learn to click through."
                    ),
                },
            },
            "required": ["question", "name", "options", "recommended", "gap_kind"],
        },
        handler=handler,
    )


def make_ask_user_tool(manifest: Manifest, *, answerer: Any = None) -> ToolSpec:
    """Build ``ask_user``: the plain agent's way to put a question to a person, in free text.

    The plain agent has no ``ask_person`` and a turn of text ends its run, so before this it could
    not ask at all. This is the smallest tool that lets it: a question in plain words, and the
    reply as the person typed it. It has none of what ``ask_person`` carries -- no options to
    choose between, no recommendation, no recorded choice, no binding a code cell can read -- so
    what the agent does with the reply is its own work, which is the point of the comparison.

    ``answerer`` is the same callable ``ask_person`` takes, handed a payload with an empty option
    list, and returns the reply text or ``None`` when nobody is reachable. The question and the
    reply are noted in the manifest and nothing else is recorded.
    """

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        question = tool_input.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ToolError("ask_user requires a non-empty 'question' in plain language.")
        payload = {
            "tool": "ask_user", "name": "", "question": question.strip(), "options": [],
            "recommended": None, "gap_kind": "", "why": str(tool_input.get("why") or ""),
        }
        reply = None
        automatic = str(getattr(answerer, "answered_by", "") or "").strip()
        if answerer is not None:
            try:
                reply = answerer(payload)
            except Exception as exc:  # noqa: BLE001 -- an unreachable person is not a crash
                manifest.note(f"ask_user: could not reach a person: {exc}"[:300])
        text = "" if reply is None else str(reply).strip()
        if not text:
            manifest.note(f"ask_user: {question.strip()!r} -> nobody answered")
            return {
                "answer": None,
                "answered_by": "nobody",
                "note": (
                    "Nobody answered. Carry on with your best judgement, and say in your answer "
                    "which reading you took and that you could not ask."
                ),
            }
        manifest.note(
            f"ask_user: {question.strip()!r} -> {text!r}"
            + (f" (answered by {automatic}; nobody was asked)" if automatic else "")
        )
        return {"answer": text, "answered_by": automatic or "person"}

    return ToolSpec(
        name="ask_user",
        description=(
            "Put one question to the person who made the request, in plain words, and get their "
            "reply as they wrote it. Use it when the request contradicts itself, when it supports "
            "two readings that give different answers, or when the choice is about what matters "
            "rather than what is true. Do NOT use it because you feel uncertain, or for anything "
            "a lookup settles. If nobody is reachable the result says so and you carry on."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The question, in plain language a non-specialist reads.",
                },
                "why": {
                    "type": "string",
                    "description": "One sentence on what turns on the answer.",
                },
            },
            "required": ["question"],
        },
        handler=handler,
    )


def resolve_answer(given: Any, options: list[Any]) -> Any | None:
    """Map what a person typed onto one of the options, or ``None`` if it maps onto none.

    A person answering in their own words is answering, and throwing that away because it did
    not match a string exactly is the system failing them rather than the reverse. Most of what
    they type is one of the options in different clothes: the number beside it, different case,
    a few words of it.

    Every rule here has to be unambiguous. A partial match that fits two options resolves to
    neither, because guessing which one they meant is worse than saying the answer was not
    recognised -- the whole point of asking was to stop the system deciding this on its own.
    """
    if given is None:
        return None
    if given in options:
        return given

    text = str(given).strip()
    if not text:
        return None

    lowered = text.casefold()
    exact = [o for o in options if str(o).strip().casefold() == lowered]
    if len(exact) == 1:
        return exact[0]

    # "2", or "option 2" -- the number beside the option as it was rendered.
    number = re.fullmatch(r"(?:option\s*)?(\d{1,2})\.?", lowered)
    if number:
        index = int(number.group(1)) - 1
        if 0 <= index < len(options):
            return options[index]

    # Their words inside one option, or one option inside their words. Only when exactly one
    # option fits: two candidates means the answer does not identify a choice.
    contained = [o for o in options if lowered in str(o).casefold()]
    if len(contained) == 1:
        return contained[0]
    containing = [o for o in options if str(o).strip().casefold() in lowered]
    if len(containing) == 1:
        return containing[0]

    return None


def _named_option(given: Any, options: list[Any]) -> Any | None:
    """The offered option the agent names, by its own text, or ``None`` if it names none.

    Narrower than :func:`resolve_answer` on purpose. That reads what a person typed, and "2" there
    means the second option; here the agent is naming a value, and 2 may be the new alternative it
    is adding.
    """
    if given in options:
        return given
    text = str(given).strip().casefold()
    matches = [o for o in options if str(o).strip().casefold() == text]
    return matches[0] if len(matches) == 1 else None


def _looks_like(declared: str, asked: str) -> bool:
    """Whether two phrasings are plainly the same question.

    Overlap of content words, not string equality. The agent declares a question in one turn and
    asks it several turns later, and it will not have kept the wording; refusing to let the run
    proceed because a word changed would enforce punctuation rather than the thing that matters,
    which is that a person was actually asked.
    """
    trivial = {
        "the", "a", "an", "of", "in", "to", "for", "and", "or", "is", "are", "be", "should",
        "how", "what", "which", "much", "many", "this", "that", "it", "we", "i", "you",
    }
    left = {w for w in re.split(r"\W+", declared.lower()) if w and w not in trivial}
    right = {w for w in re.split(r"\W+", asked.lower()) if w and w not in trivial}
    if not left or not right:
        return False
    return len(left & right) >= max(2, min(len(left), len(right)) // 3)


def _clean_name(name: str) -> str:
    """A python identifier, or empty if the agent's suggestion cannot be one."""
    cleaned = re.sub(r"\W+", "_", name.strip().lower()).strip("_")
    if not cleaned or cleaned[0].isdigit() or keyword.iskeyword(cleaned):
        return ""
    return cleaned[:60]


def _recorded_choice(manifest: Manifest, requested: str, cleaned: str) -> Choice | None:
    """The recorded choice a question names, by its exact name or its identifier form."""
    for choice in manifest.choices:
        if choice.name == requested:
            return choice
    for choice in manifest.choices:
        if _clean_name(choice.name) == cleaned:
            return choice
    return None


def _same_options(manifest: Manifest, options: list[Any], name: str) -> Choice | None:
    """A technical or rule choice under another name whose values are exactly these options."""
    offered = {str(o) for o in options}
    for choice in manifest.choices:
        if choice.name == name or choice.kind is ChoiceKind.VALUE:
            continue
        if {str(v) for v in [choice.taken, *choice.alternatives]} == offered:
            return choice
    return None


def _not_asked(choice: Choice, *, asked_as: str = "", declared: str | None = None) -> str:
    """Why a question about a technical or rule choice is refused, and how to carry on."""
    same = ""
    if asked_as and asked_as != choice.name:
        same = (
            f"The options you offered for {asked_as!r} are exactly those of {choice.name!r}, so "
            "this is the same decision under another name. "
        )
    if choice.kind is ChoiceKind.RULE:
        why = (
            f"{choice.name!r} is recorded as a rule choice, settled by the standard or "
            "convention it cites, so there is nothing for a person to decide. Technical "
            "choices are measured, not asked, and rule choices are settled, not asked."
        )
    else:
        why = (
            f"{choice.name!r} is recorded as a technical choice. Technical choices are "
            "measured, not asked: the run varies this one across its alternatives and reports "
            "how far the answer moves."
        )
    unblocked = ""
    if declared:
        unblocked = (
            f" The question you declared, {declared!r}, is marked as refused, so it no longer "
            "blocks run_code."
        )
    return (
        f"{same}{why} A choice a person must decide is recorded as value-laden with its "
        "question. If what turns on this one is what matters rather than what is true, record "
        f"{choice.name!r} again with record_choice, kind 'value' and the question a person "
        "would be asked, then ask about it under that name. Otherwise carry on with the "
        f"analysis; nobody was asked.{unblocked}"
    )
