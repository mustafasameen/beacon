"""The objects that pass between stages.

These types are the interface the whole team works against. A stage may be rewritten freely
as long as it still consumes and produces these; two people can work on adjacent stages
without coordinating, because the contract sits between them rather than in either one.

How stages are wired
--------------------

The runner does not chain stages positionally. It keeps a context dictionary keyed by the
snake-cased name of each type produced so far, inspects the parameter names of each stage's
``run()``, and supplies them from that dictionary. A stage returning a :class:`Frame` makes
``frame`` available to every later stage that declares a ``frame`` parameter, and a stage
needing the run record declares ``manifest``.

Two consequences worth knowing before writing a stage.

**Parameter names are part of the contract.** ``def run(manifest, state, frame)`` works;
``def run(m, s, f)`` does not, because nothing can be matched to it. Name a parameter after
the type it receives.

**Ordering is implied by dependencies, not by the stage number.** A stage runs once every
parameter it declares is available. This is why the numbering can carry an ``8a`` without any
special handling.

Stages 8a REPAIR and 11 FEEDBACK define no types of their own, which is why they have no
section below. REPAIR consumes :class:`Finding` objects and re-enters an earlier stage;
FEEDBACK consumes a changed :class:`Decision` or :class:`Request` and does the same. Both act
on the run rather than adding to what flows through it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from beacon.manifest import Manifest

# --------------------------------------------------------------------------------------
# 1 · INPUTS
# --------------------------------------------------------------------------------------


@dataclass
class Request:
    """What the user asked for, before any interpretation.

    The run starts from a written request, not from a dataset. Everything the analysis
    later treats as settled has to be traceable back to something here or to a recorded
    choice.
    """

    prompt: str
    #: Free-text priorities, e.g. "prioritise immediate life safety".
    priorities: list[str] = field(default_factory=list)
    #: Hard constraints, e.g. a fixed budget or a required region.
    constraints: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# 2 · FRAME
# --------------------------------------------------------------------------------------


@dataclass
class Definition:
    """One way of resolving a contested term such as "at risk" or "critical facility".

    Definitions are carried as a set rather than collapsed to one, because the choice
    between them is usually value-laden and moves the answer. The pipeline reports a result
    under each and reports what survives all of them.
    """

    name: str
    description: str
    #: Machine-readable parameters this definition implies.
    parameters: dict[str, Any] = field(default_factory=dict)
    #: Where this definition comes from: a standard, an agency practice, a stakeholder.
    provenance: str = ""


#: The canonical tokens a request may be routed on. A hazard is named here so that what was
#: asked for is recorded as one recognised token rather than as free text every reader has to
#: interpret again; what data exists for that hazard is a separate question, answered by the
#: source registry at fetch time rather than by this vocabulary.
#:
#: ``"other"`` exists so a hazard outside even this vocabulary -- drought, heat wave,
#: landslide -- is named honestly in :attr:`Frame.hazard_detail` instead of being forced onto
#: the nearest listed token. A forced mapping -- reading "landslide" as "earthquake" because
#: both are geologic, say -- would be exactly the silent-wrong-answer bug this vocabulary
#: exists to prevent: it would let a request quietly become a different request. ``"other"``
#: keeps that dishonesty out of the routing token itself: whatever happens next happens having
#: been told the truth about what was asked for.
HAZARD_VOCABULARY: frozenset[str] = frozenset(
    {"flood", "earthquake", "hurricane", "wildfire", "unspecified", "other"}
)


@dataclass
class Frame:
    """The request turned into something executable, with its gaps named rather than filled."""

    objective: str
    #: A canonical routing token from :data:`HAZARD_VOCABULARY`, and nothing else. Free text
    #: describing what was actually asked for belongs in :attr:`hazard_detail`, never here.
    hazard: str
    region: str
    #: Free-text elaboration on :attr:`hazard`: subtypes, scope caveats, or -- when
    #: ``hazard == "other"`` -- the hazard actually named that :data:`HAZARD_VOCABULARY` has
    #: no token for (for example "pluvial/urban drainage flooding not represented in
    #: available sources", or "drought"). This field never affects routing: nothing in this
    #: pipeline branches on its contents, only on :attr:`hazard`, so a long or unexpected
    #: value here can never silently change what the run does, only what it says about what
    #: was asked for.
    hazard_detail: str = ""
    #: Competing readings of the key term, carried forward together.
    definitions: list[Definition] = field(default_factory=list)
    #: Sources the frame determined are needed, by registry name.
    required_sources: list[str] = field(default_factory=list)
    #: Things the prompt left unspecified. Surfaced, never silently defaulted.
    gaps: list[str] = field(default_factory=list)
    #: Requirements that cannot be satisfied together, stated as contradictions.
    conflicts: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# 3-5 · ACQUIRE, ALIGN, STATE
# --------------------------------------------------------------------------------------

LayerRole = Literal["hazard", "population", "infrastructure", "mobility", "boundary", "terrain"]


@dataclass
class Layer:
    """One aligned spatial layer, with the alignment decisions attached to it."""

    name: str
    role: LayerRole
    #: A geopandas GeoDataFrame or a rasterio dataset, depending on ``kind``.
    data: Any
    kind: Literal["vector", "raster"]
    epsg: int
    source: str
    from_cache: bool = False
    #: How this layer was brought onto the analysis units, e.g. "zonal mean", "areal
    #: interpolation", "centroid join". Recorded because the method changes the answer.
    alignment: str | None = None


@dataclass
class State:
    """The aligned layer store the analysis stage reads from.

    Static by construction: the layers are built once and the analysis re-runs against a
    changed parameter rather than against a changing world. Time enters as a scenario
    parameter, such as an amount of warning, not as a stream.
    """

    layers: dict[str, Layer] = field(default_factory=dict)
    #: The analysis units, e.g. census tracts. Everything is reported on these.
    units: Any = None
    #: The CRS every layer has been brought into.
    epsg: int | None = None

    def by_role(self, role: LayerRole) -> list[Layer]:
        return [layer for layer in self.layers.values() if layer.role == role]


# --------------------------------------------------------------------------------------
# 6 · ANALYZE
# --------------------------------------------------------------------------------------


@dataclass
class Ranking:
    """A priority ordering of units under one definition."""

    definition: str
    #: Unit identifier to score, higher meaning higher priority.
    scores: dict[str, float]
    #: The top-k identifiers, which is what an operator actually acts on.
    top_k: list[str] = field(default_factory=list)


@dataclass
class Analysis:
    """One ranking per definition, plus what they agree on."""

    rankings: list[Ranking] = field(default_factory=list)
    #: Units in the top-k of every definition. The part of the answer no choice decided.
    robust_core: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# 7 · MEASURE
# --------------------------------------------------------------------------------------


@dataclass
class Effect:
    """How much one choice moves the priority set."""

    choice: str
    #: Share of the variation this choice explains on its own.
    first_order: float
    #: Share including every interaction it participates in. The gap between this and
    #: ``first_order`` is the part a one-at-a-time analysis cannot see.
    total_effect: float
    #: Mean movement of the priority set when this choice alone changes, in the same units as
    #: the noise floor. This, not ``total_effect``, is what the floor is a threshold for: the
    #: indices above are shares of this sweep's own variance and a share cannot be compared with
    #: a distance. ``None`` when the answer is not a set, or when the choice was pinned to one
    #: level and so was never varied.
    movement: float | None = None


@dataclass
class Sensitivity:
    """The measured behaviour of the run under its own alternatives.

    ``noise_floor`` is what makes the rest interpretable. It is the movement produced by
    resampling the input data within its own published margins of error, with no analytic
    choice changed. An effect smaller than the noise floor has not been shown to be an
    effect at all, so the threshold is measured per run rather than fixed in advance.
    """

    noise_floor: float
    effects: list[Effect] = field(default_factory=list)
    #: The floor's Monte Carlo standard error. A movement within two of them of the floor cannot be
    #: told apart from it; zero when the floor was not measured by resampling.
    noise_floor_se: float = 0.0
    #: False when no floor was measured for this run, and ``noise_floor`` is only a placeholder
    #: zero. Routing does not compare a movement with it (see :func:`beacon.check.gate.route_choice`):
    #: a technical choice that did not move the priority set settles as inert on this data, and
    #: one that did is asked. Reports say "no floor" rather than "above" a floor nobody measured.
    noise_floor_measured: bool = True
    #: Whether the variance decomposition converged well enough to be reported. The replay path
    #: sets it only when every configuration of the design was computed: the indices are exact
    #: over a complete product and an unbalanced estimate over anything less, and calling an
    #: estimate over a gappy design converged claimed an exactness it did not have.
    converged: bool = False
    #: Whether every configuration in the product was actually computed. The decomposition is
    #: exact over a complete product and an unbalanced estimate over anything less, so this is
    #: what entitles a report to the word "exact". It is the distinct flag behind ``converged``
    #: on the replay path, kept separate because the two fail differently: an unconverged
    #: decomposition from a sampler has not finished, while an incomplete one is a real
    #: measurement over fewer universes than were enumerated. The critic therefore warns about
    #: an incomplete design and blocks only on non-convergence that incompleteness does not
    #: explain.
    complete_design: bool = True
    #: When the design is incomplete, which factors carry the imbalance.
    design_gap: str = ""

    @property
    def incomplete_design(self) -> bool:
        """True when configurations of the design failed or are missing (``not complete_design``)."""
        return not self.complete_design

    def clears_floor(self, movement: float) -> bool:
        """The movement is larger than the floor by more than the floor's own uncertainty."""
        return movement > self.noise_floor + 2 * self.noise_floor_se

    def below_floor(self, movement: float) -> bool:
        """The movement is no larger than the floor, less the floor's own uncertainty."""
        return movement <= self.noise_floor - 2 * self.noise_floor_se

    def floor_verdict(self, movement: float | None) -> str:
        """"above", "at the floor" or "below" for a measured movement; "not measured" for None;
        "no floor" when no floor was measured to compare it with."""
        if movement is None:
            return "not measured"
        if not self.noise_floor_measured:
            return "no floor"
        if self.clears_floor(movement):
            return "above"
        return "below" if self.below_floor(movement) else "at the floor"

    def above_floor(self) -> list[Effect]:
        """Effects whose measured movement clears the floor and its uncertainty.

        An effect with no movement measured is not counted: nothing has shown it clears the
        floor, and a comparison against its variance share would be a share against a distance.
        """
        return [e for e in self.effects if e.movement is not None and self.clears_floor(e.movement)]


# --------------------------------------------------------------------------------------
# 8-9 · CRITIC, GATE
# --------------------------------------------------------------------------------------


@dataclass
class Finding:
    """One problem an independent check found."""

    severity: Literal["blocking", "warning", "note"]
    stage: str
    message: str
    #: What would have to change for the finding to clear.
    remedy: str = ""
    #: Which check produced this, named for what it looks at rather than for where it
    #: happened to land in the list. Several people are going to read finished runs and mark
    #: agree/disagree per finding, and that only aggregates into a per-failure-type picture if
    #: the same problem carries the same name in every run -- a position in a list does not.
    #:
    #: Written as ``check_name`` or, when one check can fire more than once in a run,
    #: ``check_name:subject`` (``required_source_missing:cdc_svi_tract``). The part before the
    #: colon is the failure type to aggregate on; the part after distinguishes the rows within
    #: one run. Empty means the producer has not been given codes yet, and a consumer should
    #: treat the identity as unstable rather than invent one.
    code: str = ""


Route = Literal["settle", "span", "ask"]


@dataclass
class Decision:
    """Where one choice was routed, and on what basis.

    ``settle`` means the run resolved it. ``span`` means the answer is reported as a range
    across the alternatives. ``ask`` means it goes to a person, because no measurement can
    settle it.
    """

    choice: str
    route: Route
    basis: str


# --------------------------------------------------------------------------------------
# 10 · OUTPUTS
# --------------------------------------------------------------------------------------


@dataclass
class PrioritySet:
    """What the system delivers.

    Not an index. The object is the set of places or assets that get acted on, together
    with a statement of which parts of that set were decided by evidence and which by a
    choice the agent or the user made.
    """

    request: Request
    frame: Frame
    analysis: Analysis
    sensitivity: Sensitivity | None
    decisions: list[Decision] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    manifest: Manifest | None = None

    @property
    def escalations(self) -> list[Decision]:
        return [d for d in self.decisions if d.route == "ask"]
