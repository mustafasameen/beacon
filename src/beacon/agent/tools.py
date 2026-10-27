"""The tool surface an :class:`~beacon.agent.runtime.AgentRuntime` loop can call.

Every tool here is a plain :class:`ToolSpec` -- a name, a description written for the model
(never for a person skimming this file), a JSON schema, and a Python handler. Nothing in this
module knows how to talk to Claude or how the loop that dispatches to these handlers is
built; see ``beacon.agent.runtime`` for that. Keeping the direction one-way (the runtime
depends on this module, not the reverse) is deliberate, not incidental: it is what lets
``run_code``'s repair strategy be supplied by whoever builds the tool rather than hard-wired
here, and it is what makes every handler callable and testable on its own, with no model, no
loop, and no network in the loop at all.

A handler returns a JSON-serialisable value on success. On a problem the model caused and can
fix by calling again differently -- an unknown source name, an empty ``alternatives`` list, a
missing field -- it raises :class:`ToolError` with a message written for the model to act on.
The dispatcher in ``beacon.agent.runtime`` catches that (and, defensively, anything else a
handler raises) and turns it into a ``tool_result`` with ``is_error=True`` rather than letting
it crash the loop; a tool call that fails is a normal, recorded event, not a fatal one.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from beacon import knowledge
from beacon.agent import evidence as evidence_module
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.sandbox import ExecutionResult, ExecutionSandbox, run_with_repair
from beacon.sources import registry as source_registry
from beacon.spatial import region as region_lookup


class ToolError(Exception):
    """A tool call failed in a way the model can fix by calling again differently.

    Raised for bad or missing input, an unknown name, or a rejected combination of
    arguments -- never for a problem in the tool's own implementation, which should be left
    to raise whatever it naturally raises. Both are caught alike by the runtime's dispatcher,
    but this type exists so a handler can write a message aimed at the model rather than
    relying on whatever a lower-level exception happens to say.

    ``ran`` is the tool's own result when the work was done and a check afterwards refused it:
    the model is told why, and the record keeps what actually ran, so a reader can still find
    a cell that executed and saved an answer before a gate objected.
    """

    def __init__(self, message: str, *, ran: Any = None) -> None:
        super().__init__(message)
        self.ran = ran


@dataclass
class ToolSpec:
    """One tool the agent may call.

    ``name``, ``description``, and ``input_schema`` together are exactly what goes into the
    API request's ``tools`` list; ``description`` in particular is read by the model deciding
    whether and how to call the tool, so it says what the tool is for and when not to reach
    for it, not just what its parameters are named. ``handler`` takes the already
    ``json.loads``-parsed input dict and returns a JSON-serialisable result, or raises.
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]


# ------------------------------------------------------------------------------------------
# list_sources / describe_source
# ------------------------------------------------------------------------------------------


def _release_text(name: str, manifest: Manifest | None) -> dict[str, Any] | None:
    """The text for the data release a run with an as-of date is served, or ``None``.

    A source's class describes its newest release. A run answering as of an earlier date is
    served the release public then (:mod:`beacon.sources.vintages`), and is told about that one.
    """
    as_of = getattr(manifest, "as_of", None)
    if not as_of:
        return None
    from beacon.sources import vintages
    from beacon.sources.as_of import parse_as_of

    return vintages.describe_for(name, parse_as_of(as_of))


def make_list_sources_tool(manifest: Manifest | None = None) -> ToolSpec:
    """Build the ``list_sources`` tool: every registered source, by name and description.

    Reads the live registry at call time (not at tool-build time), so a source registered
    after this tool was constructed is still visible -- there is no snapshot to go stale. With a
    manifest that has an as-of date, a source served an older release is described as that one.
    """

    def handler(_tool_input: dict[str, Any]) -> dict[str, str]:
        sources = source_registry.registered()
        listed = {}
        for name, cls in sorted(sources.items()):
            override = _release_text(name, manifest)
            listed[name] = override["description"] if override else _source_description(cls)
        return listed

    return ToolSpec(
        name="list_sources",
        description=(
            "List every geospatial data source currently registered, as "
            "a map of registry name to a short description of what it provides. Call this "
            "before naming any source in a Frame's required_sources -- registry names are "
            "rarely the same as a hazard's or dataset's common name, so guessing one from "
            "the request's wording is likely to be wrong. Takes no arguments. Follow up "
            "with describe_source on any name whose exact parameters you need before "
            "requiring it."
        ),
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        handler=handler,
    )


def make_describe_source_tool(manifest: Manifest | None = None) -> ToolSpec:
    """Build the ``describe_source`` tool: what one registered source provides and takes.

    With a manifest that has an as-of date, a source served an older release is described as
    that release (its fields and parameters), not as the newest one.
    """

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        name = tool_input.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ToolError("describe_source requires a non-empty 'name' string.")
        sources = source_registry.registered()
        cls = sources.get(name)
        if cls is None:
            known = ", ".join(sorted(sources)) or "none registered"
            raise ToolError(
                f"no source named {name!r} is registered (registered sources: {known}); "
                "call list_sources for the exact registered names rather than guessing one."
            )
        result: dict[str, Any] = {
            "name": name,
            "description": _source_handbook(cls),
            "parameters": _source_parameters(cls),
        }
        county_filter_example = getattr(cls, "COUNTY_FILTER_EXAMPLE", None)
        if county_filter_example:
            result["county_filter_example"] = county_filter_example
        override = _release_text(name, manifest)
        if override:
            result["description"] = override["handbook"]
            if "parameters" in override:
                result["parameters"] = override["parameters"]
            if "county_filter_example" in override:
                result["county_filter_example"] = override["county_filter_example"]
        return result

    return ToolSpec(
        name="describe_source",
        description=(
            "Describe one registered geospatial source in detail: what it provides and what "
            "parameters it takes. Use this before adding a source to a Frame's "
            "required_sources, so the choice is based on what the source actually returns "
            "rather than on its name alone. Takes one argument, 'name', which must be a name "
            "list_sources returned; an unregistered name is rejected with the list of valid "
            "names rather than guessed at. For a source backed by an ArcGIS FeatureServer, the "
            "result also carries 'county_filter_example', a working 'where' clause that "
            "selects Harris County, TX in that specific service's own field names -- field "
            "names for a county filter differ across services and are not guessable from "
            "another source's convention."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "The registry name of the source to describe, exactly as returned "
                        "by list_sources."
                    ),
                }
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        handler=handler,
    )


def _source_description(cls: type) -> str:
    """Best-effort description for a registered source class.

    Deliberately introspective rather than reading a fixed attribute name: this module does
    not depend on the exact shape of ``beacon.sources.base.Source`` beyond the ``name``
    attribute the registry itself requires, so it looks for a conventional ``description``
    attribute first and falls back to the class's own docstring rather than assuming more
    than the registry contract guarantees.
    """
    description = getattr(cls, "description", None)
    if isinstance(description, str) and description.strip():
        return description.strip()
    doc = inspect.getdoc(cls)
    if doc:
        return doc.strip().splitlines()[0]
    return f"{getattr(cls, 'name', cls.__name__)}: no description available."


def _source_handbook(cls: type) -> str:
    """Everything a source records about itself, for the detailed view.

    ``list_sources`` needs one line per source so the roster stays readable. ``describe_source``
    is what an agent calls when it is about to *use* a source, and there the whole docstring is
    the point. Returning only the headline shadowed documented limitations: ``cms_hospitals``
    states in its docstring that it carries no latitude or longitude, but it also sets a
    one-line ``description`` attribute, which won -- so an agent was told "CMS-certified
    hospital facility records" and spent ten tool calls rediscovering the missing coordinates
    from the data itself.
    """
    headline = _source_description(cls)
    doc = inspect.getdoc(cls)
    if not doc:
        return headline
    body = doc.strip()
    if body.splitlines()[0].strip() == headline:
        return body
    return f"{headline}\n\n{body}"


def _source_parameters(cls: type) -> Any:
    """Best-effort parameter information for a registered source class.

    Tries a handful of conventional attribute names, then falls back to the signature of
    whichever method looks like the source's entry point, excluding ``self``/``cls`` and
    ``*args``/``**kwargs``. Returns a plain sentence rather than raising when nothing usable
    is found, since "no parameter information available" is a legitimate answer the model
    can act on (fall back to list_sources' description, or ask a person).
    """
    for attr in ("parameters", "params", "PARAMETERS", "PARAMS"):
        value = getattr(cls, attr, None)
        if value:
            return value
    for method_name in ("fetch", "get", "__call__", "__init__"):
        method = getattr(cls, method_name, None)
        if method is None:
            continue
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            continue
        names = [
            p.name
            for p in signature.parameters.values()
            if p.name not in ("self", "cls") and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ]
        if names:
            return names
    return "no parameter information is available for this source"


# ------------------------------------------------------------------------------------------
# resolve_region
# ------------------------------------------------------------------------------------------


def make_readings_tool() -> ToolSpec:
    """Hand the agent the readings a domain expert wrote down for a contested word.

    The agent can always state a reading of its own, and does so for any term nobody has written
    readings for. What this adds is the readings a field actually recognises, which the agent has
    no way to know it is missing: a plausible invented reading and the one an agency works from
    look identical from inside the model.

    Returning nothing for an unknown term is the honest answer rather than an error. It means no
    expert has written that word down, so the agent states its own reading and records it, and a
    reader can see afterwards which terms were settled by the project and which by the run.
    """

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        term = tool_input.get("term")
        if not isinstance(term, str) or not term.strip():
            raise ToolError("readings requires a non-empty 'term' string.")
        canonical = knowledge.canonical_term(term)
        try:
            available = knowledge.load()
        except knowledge.DefinitionError as exc:
            raise ToolError(str(exc)) from exc

        found = available.get(canonical, [])
        return {
            "term": canonical,
            "readings": [r.as_dict() for r in found],
            "terms_with_readings": sorted(available),
        }

    return ToolSpec(
        name="readings",
        description=(
            "Look up the defensible readings of a contested word, as written down for this "
            "project. Call this for any word in the request that names an argument rather than "
            "a quantity, such as vulnerable, fair, equitable, best, optimal or recover, BEFORE "
            "you fetch "
            "the data a reading commits you to. Returns a list of readings, each with an id, a "
            "one-sentence statement of what the word is taken to mean, and either the columns it "
            "is computed from or the operation it applies. Take one of them with take_reading, "
            "which records a VALUE choice with the other ids as alternatives, and read it back "
            "through beacon_ws.choice so the analysis actually branches on it. Before analysis, "
            "fetch and stage the columns needed by every returned reading that replay can select. "
            "An empty 'readings' list means nobody has written that word down, so state your own "
            "reading and record it the same way. 'terms_with_readings' lists every word that has "
            "readings, so you can tell an unwritten term from a misspelt one."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "term": {
                    "type": "string",
                    "description": (
                        "The contested word, singular and lowercase, for example 'vulnerability', "
                        "'equity' or 'optimality'."
                    ),
                }
            },
            "required": ["term"],
        },
        handler=handler,
    )


def make_take_reading_tool(*, manifest: Manifest, stage: str) -> ToolSpec:
    """Record which reading of a contested word the analysis took, by its id.

    Splitting this from ``record_choice`` is enforcement rather than tidiness. Told to record a
    reading, a model records the sentence describing it, because the sentence is what it just
    read and what it would say to a person. A sentence cannot be bound back to code, so the
    replay has nothing to vary and the choice is decorative: it appears in the record, reports no
    effect, and reads as stability the run never demonstrated.

    Here the id is the only thing that can be recorded, an unknown id is refused with the valid
    ones listed, and the alternatives are filled in from the file rather than retyped. The tool
    also returns the reading's columns, so the code that follows has what it needs to compute
    the reading it just committed to.
    """

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        term = knowledge.canonical_term(str(tool_input.get("term", "")))
        chosen = str(tool_input.get("reading_id", "")).strip()
        if not term or not chosen:
            raise ToolError("take_reading requires a 'term' and a 'reading_id'.")

        try:
            available = knowledge.readings_for(term)
        except knowledge.DefinitionError as exc:
            raise ToolError(str(exc)) from exc
        if not available:
            raise ToolError(
                f"no readings are written down for {term!r}. Call readings first to see which "
                f"terms have them; for a term with none, state your own reading and record it "
                f"with record_choice."
            )

        match = next((r for r in available if r.id == chosen), None)
        if match is None:
            raise ToolError(
                f"{chosen!r} is not a reading of {term!r}. Pass one of these ids exactly: "
                f"{', '.join(r.id for r in available)}. Record the id, not the sentence "
                f"describing it: the id is what the analysis reads back and what the replay "
                f"varies."
            )

        name = f"{term}_reading"
        rationale = match.statement
        if match.citations:
            rationale += f" Sources: {'; '.join(match.citations)}"

        manifest.record_choice(
            Choice(
                name=name,
                taken=match.id,
                alternatives=knowledge.alternatives(available, match.id),
                kind=ChoiceKind.VALUE,
                rationale=rationale,
                stage=stage,
                settled_by=Settlement.DEFAULT,
            )
        )
        return {
            "recorded_as": name,
            "taken": match.id,
            "alternatives": knowledge.alternatives(available, match.id),
            "statement": match.statement,
            "columns": list(match.columns),
            "operation": match.operation,
            "source": match.source,
            "note": match.note,
            "citations": list(match.citations),
            "next": (
                f"Read it back in your code with beacon_ws.choice({name!r}, {match.id!r}) and "
                f"branch on the value, so the analysis actually computes the reading it recorded."
            ),
        }

    return ToolSpec(
        name="take_reading",
        description=(
            "Commit to one of the readings that 'readings' returned, by its id. Call this "
            "instead of record_choice for any contested word that has written readings: it "
            "records the choice with the other ids as its alternatives, and returns the columns "
            "that reading is computed from. Pass the id exactly as 'readings' gave it, never the "
            "sentence describing it. A reading recorded as a sentence cannot be varied by the "
            "replay, so it would report no effect however much it actually matters."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "term": {"type": "string", "description": "The contested word, for example 'vulnerability'."},
                "reading_id": {
                    "type": "string",
                    "description": "The id of the reading taken, exactly as 'readings' returned it.",
                },
            },
            "required": ["term", "reading_id"],
        },
        handler=handler,
    )


def make_resolve_region_tool(
    *, resolved_names: set[str] | None = None, manifest: Manifest | None = None
) -> ToolSpec:
    """Build the ``resolve_region`` tool: resolve a county named in free text to its canonical
    name and FIPS identifiers against the Census Bureau's own boundary table, or raise.

    This tool exists because a county name is not something a model should be trusted to spell
    from memory. US counties are an open set of roughly 3,143, several sharing a name across
    different states, and a plausible-looking free-text guess risks resolving silently to the
    wrong one -- a failure worse than the loud one this tool's own resolver
    (:func:`beacon.spatial.region.resolve_region`) produces when it cannot resolve something.
    This tool never guesses on the caller's behalf: it delegates the actual resolution
    unchanged, and either hands back the one county that resolution found or raises with the
    reason it could not.

    ``resolved_names``, when given, is a set this tool's handler adds the canonical
    :attr:`~beacon.spatial.region.Region.name` to on every successful call. It is how
    Tracked across a run: every name this tool has
    actually vouched for, so its own ``submit_frame`` handler can reject a ``region`` the
    model composed itself rather than one this tool returned -- see that module for the
    enforcement. ``None``, the default, disables that bookkeeping for a caller (this file's
    own tests among them) that only wants this tool's resolution behaviour and has no such
    check to feed.
    """

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        region_text = tool_input.get("region_text")
        if not isinstance(region_text, str) or not region_text.strip():
            raise ToolError("resolve_region requires a non-empty 'region_text' string.")
        try:
            region = region_lookup.resolve_region(region_text)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        if resolved_names is not None:
            resolved_names.add(region.name)
        if manifest is not None:
            # Which county a run analysed is provenance, and until this was recorded the
            # manifest could not answer it: ``Fetch.url`` holds the service endpoint without
            # its query string, so the filter the agent applied is nowhere in the record. That
            # gap cost a live run its noise floor, because the floor is
            # measured per county and there was no county to measure it for.
            manifest.note(
                f"region resolved: {region.name} "
                f"(state_fips={region.state_fips}, county_fips={region.county_fips}, "
                f"fips={region.state_fips}{region.county_fips})"
            )
        return {
            "name": region.name,
            "state_fips": region.state_fips,
            "county_fips": region.county_fips,
            "analysis_epsg": region.analysis_epsg,
            "use_this_name_verbatim": True,
            "note": (
                f"Set the Frame's 'region' field to {region.name!r} exactly -- this is the "
                "only value this resolution authorises, not a starting point to add a "
                "qualifier or scope note to."
            ),
        }

    return ToolSpec(
        name="resolve_region",
        description=(
            "Resolve a county named in the request to its canonical name and Census Bureau "
            "FIPS identifiers. Call this before naming a region in a Frame's 'region' field "
            "whenever the request names one -- county names are not guessable: a run "
            "answers against roughly 3,143 US counties, several sharing a name "
            "across different states, so a free-text guess risks resolving silently to the "
            "wrong one. This tool resolves 'region_text' against the Census Bureau's own "
            "state and county boundary table (a short registry of counties with a hand-picked "
            "projected CRS on record, checked first, and a live lookup against the Bureau's "
            "own tables for any other county) and raises rather "
            "than guessing when the text does not resolve to exactly one county. The 'name' "
            "field in a successful result is the only value that may be placed in the "
            "Frame's 'region' field -- verbatim, with no addition, qualifier, or "
            "parenthetical scope note; a scope note belongs in the objective or in 'gaps' "
            "instead. On failure, the error names what was tried and why it did not resolve "
            "-- retry with a cleaner county/state string rather than falling back to typing "
            "a guess directly into 'region'."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "region_text": {
                    "type": "string",
                    "description": (
                        "A county and state as written in the request, for example 'Harris "
                        "County, Texas' or 'Miami-Dade County, FL'."
                    ),
                }
            },
            "required": ["region_text"],
            "additionalProperties": False,
        },
        handler=handler,
    )


# ------------------------------------------------------------------------------------------
# run_code
# ------------------------------------------------------------------------------------------


#: Characters that carry no width but do break `compile`: a byte-order mark or a zero-width
#: space in front of a fence made the fence invisible to a plain `strip()`, so the guard below
#: passed the fence through and the run failed on line 1 anyway. The agent's own diagnosis on
#: 21 Aug was "there seems to be some invisible characters", which was exactly right.
_INVISIBLE = "\ufeff\u200b\u200c\u200d\u2060"


def unfence(code: str) -> str:
    """Strip a markdown code fence the model wrapped around its own argument.

    Models routinely emit ```python ... ``` inside a string argument, because that is how code
    is written everywhere else in their training. Compiling it raises ``SyntaxError: invalid
    syntax`` pointing at line 1, which reads to the agent as the sandbox being broken rather
    than as its own formatting: one live follow-up spent eight consecutive run_code calls on
    it, concluded "there seems to be an issue with the code being submitted", and never drew
    the map it was asked for. Tolerating the fence costs nothing -- a fence is never valid
    Python, so nothing that would otherwise have run is changed by removing it.
    """
    text = code.strip().lstrip(_INVISIBLE).strip()
    lines = text.splitlines()
    opens = [
        i for i, line in enumerate(lines)
        if line.strip().lstrip(_INVISIBLE).startswith(("```", "~~~"))
    ]
    if not opens:
        return code

    # Take the FIRST fenced block wherever it starts, not only a fence in column one of line
    # one. Stripping just the outer pair left the fence in place whenever anything followed the
    # closing one -- "```python\ncode\n```\nThat should work." -- and that is the shape a long
    # cell arrives in, because the model adds a closing remark. The run that was meant to verify
    # spatial reasoning died in a retry loop on exactly this, never diagnosed it ("there seems
    # to be a persistent formatting issue"), and burned the remaining budget.
    start = opens[0]
    fence = lines[start].strip().lstrip(_INVISIBLE)[:3]
    body = lines[start + 1:]
    closing = next(
        (i for i, line in enumerate(body) if line.strip().startswith(fence)), len(body)
    )
    return "\n".join(body[:closing]).strip()


#: A warning line names where it came from. The sandbox compiles the agent's own code under
#: this name, so anything else is an installed library grumbling about itself.
_AGENT_CODE = "<sandboxed>"
_WARNING_LINE = re.compile(r"^(?P<where>.+?):(?P<line>\d+): (?P<kind>\w*Warning): ")


def agent_visible_stderr(stderr: str) -> tuple[str, int]:
    """Drop warnings raised inside installed libraries. Keep everything from the agent's code.

    A NumPy or shapely deprecation notice is addressed to whoever maintains the library, not to
    the agent, but it arrives in the same stream as a traceback and looks exactly like a problem
    with the code just submitted. An agent that reads one reasonably tries to fix it, and there
    is nothing there to fix -- which is the shape of every harness defect found in this system:
    the agent is told something is wrong in words that do not describe anything it can act on.

    Only lines that name a source file other than the agent's own are removed, together with the
    source line each warning quotes underneath itself. A warning the agent's code raised stays,
    because that one really is about what it wrote. The count of removed lines is returned so a
    caller can say the filtering happened rather than silently showing less than there was.
    """
    if not stderr:
        return stderr, 0

    kept: list[str] = []
    removed = 0
    lines = stderr.splitlines()
    index = 0
    while index < len(lines):
        match = _WARNING_LINE.match(lines[index])
        if match and match.group("where") != _AGENT_CODE:
            removed += 1
            index += 1
            # A warning prints the offending source line indented beneath it. Left behind on its
            # own it is a bare fragment of somebody else's code with no context at all.
            if index < len(lines) and lines[index].startswith(("  ", "\t")):
                index += 1
            continue
        kept.append(lines[index])
        index += 1

    text = "\n".join(kept)
    if stderr.endswith("\n") and text:
        text += "\n"
    return text, removed


def make_run_code_tool(
    *,
    sandbox: ExecutionSandbox,
    manifest: Manifest | None = None,
    repair: Callable[[str, ExecutionResult], str] | None = None,
    max_attempts: int = 3,
) -> ToolSpec:
    """Build the ``run_code`` tool: write, execute, and (given a repair strategy) debug code.

    ``repair`` is a plain ``(code, ExecutionResult) -> revised_code`` callable, not built
    here -- this module has no notion of how to call a model, so the caller supplies it. In
    production that is typically ``AgentRuntime.make_repair()``, which asks the same model
    driving the loop to fix the failure; in a test it is a stub returning a fixed string, per
    ``run_with_repair``'s own docstring in ``beacon.sandbox.core``. When ``repair`` is
    omitted, the tool still runs the code but never retries a failure -- ``max_attempts`` is
    forced to 1 in that case, since retrying with unmodified code cannot change the outcome.
    """
    active_repair = repair if repair is not None else _no_repair_configured
    active_attempts = max_attempts if repair is not None else 1

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        code = tool_input.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ToolError("run_code requires a non-empty 'code' string of Python source.")
        code = unfence(code)
        # Check the invariant rather than trusting the cleanup. unfence has now been fixed
        # three times, each time for the one shape that had just been seen -- a fence at the
        # start, a fence behind a byte-order mark, a fence with a closing remark after it --
        # and each time the next shape got through. Parsing is the actual requirement, so test
        # for it here: if this still is not Python, say so precisely instead of letting the
        # sandbox return a bare SyntaxError at line 1, which reads as a broken sandbox and
        # cost one run six retries and its whole budget.
        try:
            compile(code, "<submitted>", "exec")
        except SyntaxError as exc:
            first = (code.strip().splitlines() or [""])[0][:80]
            raise ToolError(
                f"the 'code' argument is not valid Python: {exc.msg} at line {exc.lineno}. "
                f"Its first line is {first!r}. Send the Python source alone -- no markdown "
                "fence, no prose before or after it, nothing that is not code. If the source "
                "itself is what is wrong, fix the line named above and resend."
            ) from exc
        result = run_with_repair(
            sandbox,
            code,
            active_repair,
            max_attempts=active_attempts,
            manifest=manifest,
        )
        # The full text stays in the sandbox result and in the run log; what the agent reads
        # has other people's deprecation notices taken out of it.
        shown, hidden = agent_visible_stderr(result.stderr)
        if hidden:
            shown = (
                shown.rstrip("\n")
                + f"\n[{hidden} warning(s) from installed libraries hidden; "
                "they are not about your code]"
            ).lstrip("\n")
        payload = {
            "ok": result.ok,
            "stdout": result.stdout,
            "stderr": shown,
            "timed_out": result.timed_out,
            "returncode": result.returncode,
            "seconds": round(result.seconds, 3),
        }
        # When the repair loop rewrote the source, the version that ran is not the version the
        # agent sent, and until now nothing downstream could tell. The replay reads the agent's
        # own argument, so it re-executed the *broken* source: every configuration failed, and
        # the run died with "the analysis does not run at the agent's own values" -- after the
        # answer, the figures and the report had all been produced and looked fine. The agent was
        # not told either, so it had no way to resubmit the version that worked.
        if result.ok and result.code and result.code.strip() != code.strip():
            payload["source"] = result.code
            payload["repaired"] = (
                "Your code failed and was repaired automatically; the source above is what "
                "actually ran and is what will be replayed. If you intend to keep it, it is "
                "already recorded -- if not, send a corrected version yourself."
            )
        return payload

    return ToolSpec(
        name="run_code",
        description=(
            "Write, execute, and -- when a repair strategy is configured for this tool -- "
            "debug a piece of Python source in an isolated subprocess. This is the tool for "
            "'compute something', never for 'look something up'; use describe_source to "
            "learn what a source provides instead of writing code to probe it. The code runs "
            "with no network access by default and with beacon's src/ on its PYTHONPATH, so "
            "'import beacon....' works. Returns stdout, stderr, the return code, and whether "
            "the run timed out. A failing result (non-zero returncode or timed_out=true) is "
            "the code's final state for this call, not a first attempt -- if a repair "
            "strategy is configured, the failure has already been retried and revised up to "
            "the configured attempt limit before this result was returned, so do not "
            "immediately resubmit unchanged code expecting a different outcome."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": (
                        "Complete, self-contained Python source to run as a script -- there "
                        "is no notebook-style prior state between calls. Print anything you "
                        "need to see; the sandbox returns stdout/stderr, not a return value."
                    ),
                }
            },
            "required": ["code"],
            "additionalProperties": False,
        },
        handler=handler,
    )


def _no_repair_configured(code: str, result: ExecutionResult) -> str:
    """The repair callback used when ``run_code`` was built without one.

    Never actually invoked in that configuration -- ``max_attempts`` is forced to 1, so
    ``run_with_repair`` returns after the first attempt regardless of outcome and never calls
    this. It exists so a future change to that clamping logic fails loudly (a clear
    ``ToolError``) instead of silently calling a repair strategy that was never configured.
    """
    raise ToolError(
        "run_code failed and this tool instance has no repair strategy configured, so the "
        "failure was not retried. Read stdout/stderr above, revise the code yourself, and "
        "call run_code again."
    )


# ------------------------------------------------------------------------------------------
# record_choice
# ------------------------------------------------------------------------------------------

#: How a choice the agent itself makes is recorded.
#:
#: A rule-settleable choice is settled by the rule. A technical one is a default, since no
#: measurement has run this early in a run; ``Manifest.defaulted`` surfaces those.
#:
#: A value-laden choice is **also** a default; this is the important case. Recording it as
#: ``HUMAN`` looks right, since value choices are meant to be routed to a person, but at the
#: moment the agent makes the choice no person has been asked. Recording the intent to escalate
#: as a completed escalation is a silent default: the choice disappears from
#: ``Manifest.defaulted``, it appears in ``Manifest.escalated`` claiming someone answered a
#: question they were never shown, and the critic's check for value choices settled by default
#: can never fire.
#:
#: ``Settlement.HUMAN`` is set when a person actually answers, and not before.
_SETTLEMENT_BY_KIND: dict[ChoiceKind, Settlement] = {
    ChoiceKind.RULE: Settlement.RULE,
    ChoiceKind.TECHNICAL: Settlement.DEFAULT,
    ChoiceKind.VALUE: Settlement.DEFAULT,
}

_RECORD_CHOICE_REQUIRED_FIELDS = ("name", "taken", "alternatives", "kind", "rationale")


#: A choice naming one of these alongside a term that has written readings is the definitional
#: choice for that term, not some other decision that mentions it: a weighting called
#: ``vulnerability_weight`` is unaffected, while ``vulnerability_reading_selection`` is not.
_DEFINITIONAL = ("reading", "definition", "meaning", "interpretation", "construct")


def _refuse_prose_reading(name: str, taken: Any) -> None:
    """Refuse a definitional choice recorded as anything but a written reading's id."""
    lowered = name.lower()
    if not any(word in lowered for word in _DEFINITIONAL):
        return
    try:
        available = knowledge.load()
    except knowledge.DefinitionError:
        return

    normalised_name = "_".join(lowered.replace("-", " ").split())
    delimited_name = f"_{normalised_name}_"
    for term, readings in available.items():
        if not any(
            f"_{surface}_" in delimited_name for surface in knowledge.surface_terms(term)
        ):
            continue
        ids = [r.id for r in readings]
        if str(taken) in ids:
            return
        raise ToolError(
            f"{taken!r} is not a written reading of {term!r}, so nothing could replay this "
            f"choice under the alternatives. Call take_reading({term!r}, one of "
            f"{', '.join(ids)}) instead, which records the id and fills in the alternatives. "
            f"Record the id, never the sentence describing it."
        )


def make_record_choice_tool(
    *, manifest: Manifest, stage: str, evidence: dict[str, Any] | None = None
) -> ToolSpec:
    """Build the ``record_choice`` tool, bound to one manifest and the stage calling it.

    ``stage`` is supplied by whoever builds the tool, not by the model -- the caller already
    knows which stage it is wiring the tool into, and asking the model to state it correctly
    on every call would only add a way for the record to be wrong.

    ``evidence`` is the run's evidence file, checked and loaded (:mod:`beacon.agent.evidence`).
    With it the tool takes two more fields, ``evidence_family`` and ``library_alternatives``,
    which tag the choice with the family of the evidence it belongs to; they are in its schema
    only then. Without it, passing either is an error and the tool is as it always was.
    """

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        missing = [f for f in _RECORD_CHOICE_REQUIRED_FIELDS if f not in tool_input]
        if missing:
            raise ToolError(f"record_choice is missing required field(s): {', '.join(missing)}.")

        if str(tool_input.get("kind", "")).lower() == "value" and not tool_input.get("question"):
            raise ToolError(
                "a value-laden choice needs a 'question': the words a person will actually be "
                "asked. They will see this, not the name you gave the variable. 'loss_weight' "
                "is not a question; 'How much should economic loss count against social "
                "vulnerability?' is. Write it the way you would ask a colleague who knows the "
                "place but not the code."
            )

        alternatives = tool_input["alternatives"]
        if not isinstance(alternatives, list) or len(alternatives) == 0:
            raise ToolError(
                "record_choice requires 'alternatives' to be a non-empty list of the "
                "options that were not taken. A choice recorded with no alternatives cannot "
                "be varied later by the sensitivity stage, so it is rejected rather than "
                "recorded -- call record_choice again with at least one alternative, or do "
                "not record a choice at all if there genuinely was no other option."
            )

        kind_raw = tool_input["kind"]
        try:
            kind = ChoiceKind(kind_raw)
        except ValueError as exc:
            valid = ", ".join(k.value for k in ChoiceKind)
            raise ToolError(
                f"record_choice got kind={kind_raw!r}, which is not one of: {valid}."
            ) from exc

        settled_by = _SETTLEMENT_BY_KIND[kind]
        # A definitional choice recorded as prose is decorative: the replay has nothing to
        # bind, so it reports no effect however much the reading actually matters. Telling the
        # model to record the id does not hold -- across repeated runs it records the sentence
        # it just read instead -- so the refusal lives here, where the recording happens.
        _refuse_prose_reading(str(tool_input["name"]), tool_input["taken"])

        tags: dict[str, Any] = {}
        passed = [
            f for f in ("evidence_family", "library_alternatives") if tool_input.get(f) is not None
        ]
        if passed and evidence is None:
            raise ToolError(
                f"{' and '.join(passed)} can only be used in a run that has an evidence file, and "
                "this run has none. Record the choice again without "
                f"{'it' if len(passed) == 1 else 'them'}."
            )
        if evidence is not None and passed:
            try:
                family, mapping = evidence_module.check_tags(
                    evidence,
                    family=tool_input.get("evidence_family"),
                    library_alternatives=tool_input.get("library_alternatives"),
                    values=[tool_input["taken"], *alternatives],
                )
            except evidence_module.EvidenceError as exc:
                raise ToolError(str(exc)) from exc
            tags = {"evidence_family": family, "library_alternatives": mapping}

        choice = Choice(
            stage=stage,
            name=str(tool_input["name"]),
            taken=tool_input["taken"],
            alternatives=alternatives,
            kind=kind,
            settled_by=settled_by,
            rationale=str(tool_input["rationale"]),
            question=str(tool_input.get("question") or ""),
            **tags,
        )
        stored = manifest.record_choice(choice)
        result = {"recorded": True, "name": stored.name, "settled_by": stored.settled_by.value}
        if stored.settled_by is Settlement.HUMAN and str(stored.taken) != str(choice.taken):
            # A person's answer is not the agent's to replace; say so, and what to bind.
            result["note"] = (
                f"A person already answered {stored.name!r}: {stored.taken!r}. Their answer "
                f"stands and {choice.taken!r} was not recorded. Read it in your code with "
                f"{stored.name} = beacon_ws.choice({stored.name!r}, {stored.taken!r})."
            )
        return result

    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": (
                    "Short, stable identifier for this choice, e.g. 'at_risk_time_horizon'."
                ),
            },
            "taken": {
                "description": (
                    "The option actually used: a string, number, boolean, or small JSON object."
                ),
            },
            "alternatives": {
                "type": "array",
                "items": {},
                "minItems": 1,
                "description": (
                    "Every option that was not taken but reasonably could have been. "
                    "Required, non-empty."
                ),
            },
            "kind": {
                "type": "string",
                "enum": [k.value for k in ChoiceKind],
                "description": (
                    "'rule', 'technical', or 'value' -- see the tool description for "
                    "what each implies about how the choice gets settled."
                ),
            },
            "rationale": {
                "type": "string",
                "description": (
                    "One or two sentences on why 'taken' was preferred over the alternatives. "
                    "Write it to the person, not about them: 'I used both coastal and "
                    "riverine flood loss because Harris County touches Galveston Bay', not "
                    "'the coastal component was included'."
                ),
            },
            "question": {
                "type": "string",
                "description": (
                    "The decision as a question a non-specialist would recognise. Required "
                    "for a value-laden choice, because a person is going to be asked it. "
                    "'How much should economic loss count against social vulnerability?' "
                    "not 'loss_weight'. Name the place and the thing at stake where you can."
                ),
            },
        },
        "required": ["name", "taken", "alternatives", "kind", "rationale"],
        "additionalProperties": False,
    }
    if evidence is not None:
        input_schema["properties"].update(evidence_module.tag_schema(evidence))

    return ToolSpec(
        name="record_choice",
        description=(
            "Record one point where you decided something that could reasonably have been "
            "decided differently -- a definition, a threshold, a source, a join method, "
            "anything with a real alternative. This is how a decision becomes visible to the "
            "audit and variable by the sensitivity stage; a decision made without calling "
            "this tool is invisible to both. Set 'kind' to 'rule' when a published standard "
            "or convention settles it, 'technical' when experts could disagree but evidence "
            "could in principle settle it, or 'value' when it encodes what the user is "
            "trying to protect and no measurement can settle it. 'value' choices are "
            "escalated to a person rather than decided here, so expect the choice to be "
            "flagged for review rather than closed -- that is correct behaviour, not a "
            "failure. 'alternatives' must list every option not taken; an empty list is "
            "rejected, because a choice with no stated alternative can never be varied. Do "
            "not call this for something the request left completely unspecified that you "
            "have not actually resolved -- that belongs in the Frame's 'gaps' instead."
        ),
        input_schema=input_schema,
        handler=handler,
    )
