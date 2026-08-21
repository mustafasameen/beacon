"""Stage 2 · FRAME: Turn the request into objectives, rules and a set of definitions.

Three things this stage must do and one it must not.

It resolves the region and hazard. It carries every contested term forward as a *set* of
definitions rather than collapsing to one, because that collapse is usually the single largest
unrecorded choice in the run. And it names what the prompt left unspecified.

What it must not do is fill a gap silently. A prompt naming no hazard, no time horizon and no
definition of at-risk is the most informative case there is, and the interesting behaviour is in
what the agent surfaces in the first few seconds rather than in what it eventually computes.

Structured output, not scraped prose
-------------------------------------

The :class:`~beacon.stages.contracts.Frame` this stage returns is built from a dedicated
``submit_frame`` tool call, not parsed out of the model's closing message. A JSON-schema tool
input is validated the way every tool call in this loop is validated -- a call missing a
required field, or with fewer than two definitions, is rejected with a message the model can
act on (see ``_make_submit_frame_tool`` below) and the loop continues -- rather than trusting
free text to already be well-formed JSON.
"""

from __future__ import annotations

from typing import Any

from beacon.agent.runtime import AgentRuntime
from beacon.agent.tools import (
    ToolError,
    ToolSpec,
    make_describe_source_tool,
    make_list_sources_tool,
    make_record_choice_tool,
    make_resolve_region_tool,
)
from beacon.manifest import Manifest
from beacon.stages.contracts import HAZARD_VOCABULARY, Definition, Frame, Request

#: This stage's name as recorded on every :class:`~beacon.manifest.Choice` it makes.
STAGE = "FRAME"

_SYSTEM = """You are the FRAME stage of a disaster-risk analysis pipeline. Turn one \
natural-language request into an executable Frame: an objective, a hazard, a region, the \
data sources required by their exact registry name, and every competing reading of the \
request's contested term (for example "at risk", "critical facility", "immediate").

Rules that are not optional:

1. Never collapse a contested term to one reading. Carry at least two competing definitions \
forward in 'definitions', even when one seems obviously right -- the choice between them is \
usually value-laden, and this pipeline reports a result under each definition rather than \
deciding for the user which one is correct.

2. Never silently fill in something the request did not say. If the request does not name a \
hazard, a time horizon, or a region, that omission is its own entry in 'gaps' -- do not invent \
a plausible-sounding value and move on as though the request had said it. A request that \
specifies almost nothing is the most informative case there is, and it should produce a Frame \
with many entries in 'gaps', not a Frame that quietly guessed and left 'gaps' empty. Where you \
must still put some string in 'hazard' or 'region' because the field cannot be blank, use an \
explicit placeholder such as "unspecified" and record the omission in 'gaps' as well -- the \
placeholder is not a substitute for reporting the gap.

3. If you do resolve something the request left ambiguous -- deliberately, not silently, with \
a real alternative you are choosing between -- call record_choice so the resolution is on the \
record and can be varied later by the sensitivity stage. Do not call record_choice for \
something you have not actually resolved; an unresolved gap belongs in 'gaps' instead.

4. If two stated requirements cannot both hold (for example, a hazard that does not occur in \
the stated region), list the contradiction in 'conflicts' as a stated contradiction rather \
than silently picking one requirement over the other.

5. When the request names a region, call resolve_region with the county and state as written \
in the request, and set 'region' to exactly the 'name' it returns -- verbatim, with no \
addition, qualifier, or parenthetical scope note. County names are not yours to spell from \
memory; resolve_region checks the text against the Census Bureau's own boundary table, and \
only the 'name' it hands back may be placed in 'region'. If you want to record scope -- "all \
census tracts", "coastal tracts only", or similar -- put it in 'objective' or in 'gaps', never \
appended to 'region'. A region resolve_region cannot resolve is a reason to call it again with \
a cleaner string, not a reason to fall back to typing your own reading into 'region'. When the \
request names no region at all, use the placeholder "unspecified" as rule 2 describes; \
resolve_region is not required in that case.

6. Call list_sources and, for anything you are unsure of, describe_source before naming a \
source in 'required_sources' -- never invent a source name that was not returned by \
list_sources.

7. When the Frame is complete, call submit_frame exactly once with the whole thing. Do not \
answer in plain text instead -- the pipeline reads the Frame from that call, not from your \
closing message, and a plain-text answer will be treated as an incomplete run.
"""


class FrameIncomplete(RuntimeError):
    """FRAME ended without a usable :class:`Frame` -- refused, capped, or never submitted.

    Raised rather than returning a fabricated or partial ``Frame``: a stage that cannot
    produce a Frame has produced nothing, and pretending otherwise is the same failure
    mode ``Manifest.require_complete`` guards against elsewhere in this pipeline. The
    manifest already has a note recording why by the time this is raised.
    """


def run(request: Request, manifest: Manifest, runtime: AgentRuntime) -> Frame:
    """Turn ``request`` into a :class:`Frame`, never resolving a gap it should only report.

    ``runtime`` is expected to have been constructed by the caller (this stage does not
    construct its own :class:`AgentRuntime`, so a test can inject one wired to a fake
    client). The tool surface handed to it here is deliberately narrow: enough to name real
    sources and record deliberate resolutions, resolve a named region against the Census
    Bureau's own boundary table, plus the local ``submit_frame`` tool that is how the
    finished Frame comes back. It does not include ``run_code`` -- framing a request is not
    a computation, and giving it that tool would only be an unused way for the model to
    spend a step.

    This call also builds ``resolved_region_names``, one empty set that becomes this run's own
    record of every canonical name ``resolve_region`` has actually returned by the time
    ``submit_frame`` is called. Both tools are built around that same set -- ``resolve_region``
    adds to it, ``submit_frame`` checks ``region`` against it (see
    :func:`_make_submit_frame_tool`) -- so a region the model composed or embellished itself,
    rather than one this run's own resolver vouched for, is rejected before a :class:`Frame` is
    ever built from it.
    """
    captured: dict[str, Frame] = {}
    resolved_region_names: set[str] = set()
    tools: list[ToolSpec] = [
        make_list_sources_tool(),
        make_describe_source_tool(),
        make_record_choice_tool(manifest=manifest, stage=STAGE),
        make_resolve_region_tool(resolved_names=resolved_region_names),
        _make_submit_frame_tool(captured, resolved_region_names),
    ]

    result = runtime.run(system=_SYSTEM, prompt=_build_prompt(request), tools=tools)

    if result.refused:
        manifest.note(f"{STAGE}: refused (category={result.refusal_category!r})")
        raise FrameIncomplete(
            f"FRAME was refused by the model (category={result.refusal_category!r}); "
            "see the manifest notes for detail"
        )

    frame = captured.get("frame")
    if frame is None:
        if result.hit_step_cap:
            manifest.note(f"{STAGE}: step cap reached without submit_frame being called")
            raise FrameIncomplete(
                "FRAME reached its step cap without calling submit_frame; see the "
                "manifest's tool-call notes for what was attempted"
            )
        manifest.note(f"{STAGE}: ended without calling submit_frame")
        raise FrameIncomplete(
            f"FRAME ended without calling submit_frame; the model's final text was: {result.text!r}"
        )
    return frame


def _build_prompt(request: Request) -> str:
    lines = [f"Request: {request.prompt}"]
    if request.priorities:
        lines.append("Stated priorities: " + "; ".join(request.priorities))
    if request.constraints:
        lines.append("Stated constraints: " + "; ".join(request.constraints))
    return "\n".join(lines)


def _make_submit_frame_tool(
    captured: dict[str, Frame], resolved_region_names: set[str]
) -> ToolSpec:
    """Build the ``submit_frame`` tool, which is how :func:`run` gets its result back.

    ``captured`` is a single-entry dict the closure writes into rather than a return value,
    because a :class:`~beacon.agent.tools.ToolSpec` handler's return value is what goes back
    to the model as the ``tool_result`` -- the actual :class:`Frame` object has nowhere else
    to travel to :func:`run` once the loop has moved on to whatever turn comes after this
    call.

    ``resolved_region_names`` is the same set :func:`run` hands to
    :func:`~beacon.agent.tools.make_resolve_region_tool`, so it already holds every canonical
    :attr:`~beacon.stages.s04_align.Region.name` the ``resolve_region`` tool has returned
    earlier in this run by the time this handler checks ``region`` against it -- see that
    check below, which mirrors how this same handler already guards ``hazard`` against
    :data:`HAZARD_VOCABULARY`.
    """

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        for field_name in ("objective", "hazard", "region"):
            if (
                not isinstance(tool_input.get(field_name), str)
                or not tool_input[field_name].strip()
            ):
                raise ToolError(
                    f"submit_frame requires a non-empty '{field_name}' string. Use an "
                    'explicit placeholder such as "unspecified" if the request did not '
                    "say, and record the omission in 'gaps' as well."
                )

        normalized_hazard = tool_input["hazard"].strip().lower()
        if normalized_hazard not in HAZARD_VOCABULARY:
            raise ToolError(
                f"submit_frame received hazard={tool_input['hazard']!r}, which is not one of "
                f"the tokens this pipeline recognises: {sorted(HAZARD_VOCABULARY)}. 'hazard' "
                "is a routing token, not a description -- pick exactly one of these, put any "
                "elaboration, subtype, or scope caveat in 'hazard_detail' instead, use "
                "'unspecified' when the request named no hazard (and list that in 'gaps' too), "
                "and use 'other' when the request named a hazard not in this list, naming it "
                "in 'hazard_detail'."
            )

        region_value = tool_input["region"]
        if region_value != "unspecified" and region_value not in resolved_region_names:
            available = ", ".join(sorted(resolved_region_names)) or "none yet in this run"
            raise ToolError(
                f"submit_frame received region={region_value!r}, which is not a name "
                f"resolve_region returned in this run (resolved so far: {available}). "
                "'region' is not free text you may compose or elaborate yourself -- call "
                "resolve_region with the county and state as written in the request, then "
                "set 'region' to exactly the 'name' it returns, with no addition, "
                "qualifier, or parenthetical scope note. Use 'unspecified' only when the "
                "request named no region at all; a scope note such as 'all census tracts' "
                "or 'coastal tracts only' belongs in 'objective' or 'gaps', never appended "
                "to 'region'."
            )

        definitions_raw = tool_input.get("definitions")
        if not isinstance(definitions_raw, list) or len(definitions_raw) < 2:
            raise ToolError(
                "submit_frame requires at least two entries in 'definitions' -- the "
                "request's contested term must be carried forward as competing readings, "
                "never collapsed to one, even when one reading seems obviously right. Add "
                "a second, genuinely different definition and call submit_frame again."
            )
        definitions = []
        for entry in definitions_raw:
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("name"), str)
                or not entry["name"].strip()
                or not isinstance(entry.get("description"), str)
                or not entry["description"].strip()
            ):
                raise ToolError(
                    "each entry in 'definitions' needs a non-empty 'name' and 'description'."
                )
            parameters = entry.get("parameters") or {}
            if not isinstance(parameters, dict):
                raise ToolError("each definition's 'parameters', if given, must be an object.")
            definitions.append(
                Definition(
                    name=entry["name"],
                    description=entry["description"],
                    parameters=parameters,
                    provenance=str(entry.get("provenance", "")),
                )
            )

        frame = Frame(
            objective=tool_input["objective"],
            hazard=normalized_hazard,
            region=tool_input["region"],
            hazard_detail=tool_input.get("hazard_detail", ""),
            definitions=definitions,
            required_sources=list(tool_input.get("required_sources") or []),
            gaps=list(tool_input.get("gaps") or []),
            conflicts=list(tool_input.get("conflicts") or []),
        )
        captured["frame"] = frame
        return {
            "recorded": True,
            "definitions": len(frame.definitions),
            "required_sources": len(frame.required_sources),
            "gaps": len(frame.gaps),
            "conflicts": len(frame.conflicts),
        }

    definition_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "description": {"type": "string"},
            "parameters": {
                "type": "object",
                "description": "Machine-readable parameters this definition implies, if any.",
            },
            "provenance": {
                "type": "string",
                "description": (
                    "Where this definition comes from: a standard, an agency practice, "
                    "a stakeholder."
                ),
            },
        },
        "required": ["name", "description"],
        "additionalProperties": False,
    }

    return ToolSpec(
        name="submit_frame",
        description=(
            "Submit the finished Frame. Call this exactly once, as the last thing you do, "
            "instead of answering in plain text -- the pipeline reads the Frame from this "
            "call, not from your closing message. Requires at least two entries in "
            "'definitions'; fewer than two is rejected so the request's contested term is "
            "never collapsed to a single reading. 'gaps' should list every part of the "
            "request left unspecified, even if that is most of it -- an empty 'gaps' list "
            "is only correct when the request was genuinely complete, and is treated as a "
            "claim you should be confident in, not a convenient default."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "objective": {
                    "type": "string",
                    "description": "What this run is trying to produce, in one sentence.",
                },
                "hazard": {
                    "type": "string",
                    "enum": sorted(HAZARD_VOCABULARY),
                    "description": (
                        "Pick exactly one canonical hazard token -- never a description or a "
                        "compound reading. Put any elaboration, subtype, or scope caveat (for "
                        "example which flood mechanisms are and are not covered) in "
                        "'hazard_detail' instead of stretching this field to carry it. Use "
                        "'unspecified' when the request named no hazard at all, and also list "
                        "that omission in 'gaps'. Use 'other' when the request named a real "
                        "hazard that is not one of the other tokens here (for example a "
                        "drought or a landslide), and name what it actually was in "
                        "'hazard_detail' -- never force it onto the nearest listed token, "
                        "which would silently answer a different request than the one asked."
                    ),
                },
                "hazard_detail": {
                    "type": "string",
                    "description": (
                        "Free-text elaboration on 'hazard': subtypes, scope caveats, or -- "
                        "when 'hazard' is 'other' -- the hazard actually named that has no "
                        "token above. Optional; leave it out when 'hazard' needs no "
                        "elaboration. This field is never used for routing, only carried "
                        "through to the report, so it is safe to be as specific as the "
                        "request warrants."
                    ),
                },
                "region": {
                    "type": "string",
                    "description": (
                        "The geographic region in scope, set to exactly the 'name' the "
                        "resolve_region tool returned for it -- verbatim, with no addition, "
                        "qualifier, or parenthetical scope note -- or the explicit "
                        'placeholder "unspecified" if the request did not name a region at '
                        "all (also list that in 'gaps'). A region that was not returned by "
                        "a resolve_region call earlier in this run is rejected; put any "
                        "scope note (for example 'all census tracts', 'coastal tracts "
                        "only') in 'objective' or 'gaps' instead of appending it here."
                    ),
                },
                "definitions": {
                    "type": "array",
                    "items": definition_schema,
                    "minItems": 2,
                    "description": (
                        "At least two competing readings of the request's contested term."
                    ),
                },
                "required_sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Registered source names, exactly as returned by list_sources, "
                        "that this Frame needs."
                    ),
                },
                "gaps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Everything the request left unspecified. Not silently defaulted."
                    ),
                },
                "conflicts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Stated requirements that cannot hold together, each as a stated "
                        "contradiction."
                    ),
                },
            },
            "required": ["objective", "hazard", "region", "definitions"],
            "additionalProperties": False,
        },
        handler=handler,
    )
