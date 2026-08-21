"""Stage 6 - ANALYZE - Produce one ranking per definition, and the core they agree on.

The defining feature of this stage is that it never collapses "at risk" to one meaning. It
builds four different, individually defensible rankings of the same tract units and reports
all four side by side, plus what they agree on. Which places come out on top depends on which
of the four is trusted, and that dependency is the finding, not something to be averaged away
before anyone sees it:

1. ``social_vulnerability_first``: physical flood exposure (the greater of the mapped flood
   zone share and a low-elevation susceptibility signal) gated by social vulnerability. A
   tract only scores highly here if it is both exposed and poorly positioned to absorb the
   loss.
2. ``economic_loss_first``: ranked purely by expected annual loss in dollars. Favours
   expensive property regardless of who lives there, which is deliberate: it exists to
   disagree with the first definition, not to approximate it.
3. ``equal_weighted_composite``: normalized social vulnerability and normalized expected
   annual loss, averaged with equal weight. The naive default when nobody has expressed a
   preference between the two.
4. ``stakeholder_weighted``: the same two normalized components, averaged with an unequal
   weight. THE WEIGHTS ARE ILLUSTRATIVE. They were not elicited from any community, agency,
   or stakeholder group, and are recorded as a value-laden Choice (``kind=ChoiceKind.VALUE``,
   ``settled_by=Settlement.DEFAULT``) precisely so nobody downstream mistakes a demonstration
   weighting for a settled community preference.

Normalization before combination
---------------------------------

A dollar figure and a percentile are not on the same scale. Averaging them raw lets whichever
one has the larger numeric magnitude decide the answer regardless of the weight applied.
Min-max normalization prevents that: every column is rescaled the same way, by the method
recorded in the ``normalization_method`` Choice, before any two columns are combined.
``economic_loss_first`` is the one ranking left in raw dollars, because it never combines
EAL_VALT with anything else, and the dollar figure is more directly readable than an abstract
index built from a single input.

Where the robust core, its converse, and the trade-off summary are reported
------------------------------------------------------------------------------

:class:`~beacon.stages.contracts.Analysis` has exactly two fields: ``rankings`` and
``robust_core``. Two further results this stage is asked to produce, the units that appear in
exactly one definition's top-k and the invariant/contested/switch-point summary of the
social-vulnerability-versus-economic-loss trade-off, have no field of their own on that
contract, and this module does not modify ``contracts.py`` to add one. They are written to
``manifest.notes`` instead, where any reader of the run record can find them, and the
underlying computations (:func:`exactly_one_of`, :func:`pairwise_overlap`, and the
``stability`` result from :mod:`beacon.analysis.tradeoff`) are exposed as plain functions so a
caller who wants the values themselves, rather than the note string, can recompute them from
``analysis.rankings`` directly.

Reading the units frame
-------------------------

``state.units`` is read by column name, not by position: :data:`SOCIAL_VULNERABILITY_COL`
(``RPL_THEMES``, an overall social vulnerability percentile), :data:`ECONOMIC_LOSS_COL`
(``EAL_VALT``, expected annual loss in dollars), :data:`FLOOD_EXPOSURE_COL` (the areal share
of the tract in a high-risk flood zone), and :func:`resolve_elevation_column` (whichever elevation
statistic). A frame missing any of them raises :class:`MissingColumnError` before any score is
computed, naming the missing column, rather than letting a formula several calls deep fail
with a bare ``KeyError`` that names the symptom and not the cause.

``top_k`` is accepted as an optional keyword argument with a module default rather than a
required positional parameter, because the runner wires stages together by matching parameter
names to types available in its context dictionary (see the module docstring of
``beacon.stages.contracts``), and no stage upstream of ANALYZE produces a bare ``int`` for it
to supply. Leaving it a defaulted keyword preserves ``run(state, frame, manifest) -> Analysis``
as the contract signature the runner expects, while still letting a caller, including a test,
choose a different budget.

Overriding a recorded choice
-------------------------------

``overrides`` maps a choice name -- one of :data:`OVERRIDABLE_CHOICES` -- to a level to force
instead of this module's own default, exactly parallel to the same parameter on
:func:`beacon.stages.s04_align.run`. This is what lets :mod:`beacon.stages.s07_measure` vary
one of this stage's own recorded choices and measure how far the priority set moves: it calls
this stage once per configuration, forcing a different level each time, against the same
already-built :class:`~beacon.stages.contracts.State`. ``top_k`` is itself one of the four
overridable choices; when ``overrides`` carries a ``"top_k"`` entry it takes precedence over
the ``top_k`` parameter, which continues to supply the un-overridden default the way
``DEFAULT_NORMALIZATION``, ``DEFAULT_EXPOSURE_COMBINER`` and ``DEFAULT_STAKEHOLDER_WEIGHTS`` do
for the other three. A forced choice is still recorded as a :class:`~beacon.manifest.Choice`
with the same alternatives it would otherwise carry, but its rationale says the level was
forced rather than selected. An override naming a choice this stage does not record raises
immediately, for the same reason ``s04_align.run`` raises on one: silently accepting an
unrecognised key would let a sensitivity run appear to vary something it never touched.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from beacon.analysis.tradeoff import stability, weight_sweep
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.stages.contracts import Analysis, Frame, Ranking, State

__all__ = [
    "MissingColumnError",
    "SOCIAL_VULNERABILITY_COL",
    "ECONOMIC_LOSS_COL",
    "FLOOD_EXPOSURE_COL",
    "ELEVATION_PREFIX",
    "OVERRIDABLE_CHOICES",
    "resolve_elevation_column",
    "run",
    "robust_core_of",
    "exactly_one_of",
    "pairwise_overlap",
]

# --------------------------------------------------------------------------------------
# the units frame's contract: which columns this stage reads, by name
# --------------------------------------------------------------------------------------

#: Overall social vulnerability percentile, 0 to 1. From the CDC/ATSDR Social
#: Vulnerability Index convention; higher means more vulnerable.
SOCIAL_VULNERABILITY_COL = "RPL_THEMES"

#: Expected annual loss in dollars. From the FEMA National Risk Index convention.
ECONOMIC_LOSS_COL = "EAL_VALT"

#: Areal share (0 to 1) of the tract inside a high-risk (mapped Special Flood Hazard
#: Area) flood zone.
FLOOD_EXPOSURE_COL = "flood_zone_share"

#: Mean elevation of the tract, in meters. Lower values indicate greater susceptibility
#: to flooding that this stage treats as a signal independent of the mapped flood zone.
ELEVATION_PREFIX = "elevation_"

#: Resolved per run rather than fixed, because the alignment stage names its elevation column
#: after the statistic it actually took: ``elevation_min_m``, ``elevation_mean_m`` and so on.
#: Hard-coding one of those here would force the upstream stage either to always take that
#: statistic or to label a column after a statistic it does not hold. The second reads as a
#: real value under the wrong label, so the name stays honest upstream and this stage adapts
#: instead. Which statistic was taken is recorded as a Choice on the manifest, which is where
#: the sensitivity stage reads it from.

#: Preferred tract identifier column. Falls back to the frame's index when absent.
UNIT_ID_COL = "GEOID"

#: Columns matched by exact name. Elevation is deliberately absent: it is resolved by prefix
#: through :func:`resolve_elevation_column`, because its full name carries the statistic the
#: alignment stage actually took.
REQUIRED_COLUMNS: tuple[str, ...] = (
    SOCIAL_VULNERABILITY_COL,
    ECONOMIC_LOSS_COL,
    FLOOD_EXPOSURE_COL,
)

NORMALIZATION_METHODS: tuple[str, ...] = ("min_max", "percentile_rank", "z_score")
DEFAULT_NORMALIZATION = "min_max"

TOP_K_ALTERNATIVES: tuple[int, ...] = (10, 20, 50, 100)
DEFAULT_TOP_K = 20

EXPOSURE_COMBINERS: tuple[str, ...] = ("max", "mean")
DEFAULT_EXPOSURE_COMBINER = "max"

#: Illustrative only. See the ``stakeholder_weighting`` Choice recorded in :func:`run`
#: for the reason this is not, and must never be presented as, an elicited preference.
DEFAULT_STAKEHOLDER_WEIGHTS: dict[str, float] = {
    "social_vulnerability": 0.7,
    "economic_loss": 0.3,
}
STAKEHOLDER_WEIGHT_ALTERNATIVES: tuple[dict[str, float], ...] = (
    {"social_vulnerability": 0.5, "economic_loss": 0.5},
    {"social_vulnerability": 0.3, "economic_loss": 0.7},
    {"social_vulnerability": 1.0, "economic_loss": 0.0},
    {"social_vulnerability": 0.0, "economic_loss": 1.0},
)

#: The four choices this stage records, and the only valid keys for ``overrides`` on
#: :func:`run`. See that function's own docstring and the module docstring's "Overriding a
#: recorded choice" section.
OVERRIDABLE_CHOICES: frozenset[str] = frozenset(
    {"normalization_method", "physical_exposure_combiner", "stakeholder_weighting", "top_k"}
)


class MissingColumnError(ValueError):
    """Raised when the units frame lacks a column this stage needs to read by name.

    Every score in this module is built from a small set of named columns rather than
    positional ones, so a missing column has to be caught here, at the boundary, and
    reported with its name. The alternative is a bare ``KeyError`` raised from wherever
    a formula first touches the missing column, several calls deep, which names the
    symptom rather than the cause and gives no hint of which of the four required
    inputs was left out.
    """


def resolve_elevation_column(units: Any) -> str:
    """Find the elevation column without assuming which statistic produced it.

    Raises rather than guessing when there is no candidate or more than one. Picking one of
    several silently would mean the analysis quietly depended on a statistic nobody chose, and
    ranking tracts by mean against by minimum is not a cosmetic difference: on Harris County,
    mean and maximum disagree on which tracts rank highest.
    """
    candidates = sorted(c for c in units.columns if c.startswith(ELEVATION_PREFIX))
    if not candidates:
        raise MissingColumnError(
            f"no column starting with {ELEVATION_PREFIX!r} is present. The alignment stage "
            "names this column after the zonal statistic it took, for example "
            "'elevation_min_m'. Run ALIGN before ANALYZE."
        )
    if len(candidates) > 1:
        raise MissingColumnError(
            f"several elevation columns are present ({', '.join(candidates)}), so which "
            "statistic the analysis should use is ambiguous. Pass one explicitly rather than "
            "letting this stage pick."
        )
    return candidates[0]



# --------------------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------------------


def _require_columns(units: Any, columns: tuple[str, ...]) -> None:
    """Fail before any score is computed if the units frame cannot supply ``columns``.

    Checking every required column up front, rather than letting each formula reach
    into ``units`` as it needs a value, means a run with an incomplete frame fails on
    its first line of real work instead of partway through a normalization or a
    weighted sum, where the traceback would point at arithmetic rather than at the
    missing input.
    """
    if units is None or not hasattr(units, "columns"):
        raise MissingColumnError(
            "s06_analyze: state.units must be a pandas.DataFrame or geopandas."
            f"GeoDataFrame with named columns; got {type(units).__name__}."
        )
    missing = [c for c in columns if c not in units.columns]
    if missing:
        raise MissingColumnError(
            f"s06_analyze: units frame is missing required column(s) {missing}. "
            f"This stage reads {list(columns)} by name from state.units and cannot "
            f"score a tract without them. Columns present: {list(units.columns)}."
        )
    # Resolved separately, and here rather than at first use, so an absent or ambiguous
    # elevation column fails alongside the others instead of partway through a normalization.
    resolve_elevation_column(units)


def _unit_ids(units: Any) -> pd.Index:
    """Return the tract identifier for every row, preferring a ``GEOID`` column.

    ``GEOID`` is the standard tract identifier in both the Social Vulnerability Index
    and the National Risk Index, so it is checked first; a frame that instead carries
    the identifier as its index, which is the common shape after a geopandas spatial
    join, is supported by falling back to that index rather than requiring a caller to
    add a redundant column.
    """
    if UNIT_ID_COL in units.columns:
        return pd.Index(units[UNIT_ID_COL].astype(str).to_numpy(), name=UNIT_ID_COL)
    return units.index.astype(str)


def _check_unique_ids(ids: pd.Index) -> None:
    """Fail clearly on duplicate identifiers rather than let them collide silently.

    A ranking's ``scores`` dict and a robust core built by intersecting ``top_k`` sets
    are only meaningful over distinct units; a duplicate identifier would let one row
    silently overwrite another's score with no indication that anything was lost.
    """
    if ids.duplicated().any():
        dupes = sorted(set(ids[ids.duplicated()]))
        raise ValueError(
            f"s06_analyze: unit identifiers are not unique, e.g. {dupes[:5]}. "
            "A ranking and the robust core built from it are only meaningful over "
            "distinct units."
        )


def _validate_overrides(overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Check every key in ``overrides`` names a choice this stage actually records.

    Mirrors :func:`beacon.stages.s04_align._validate_overrides` for the same reason: an
    override naming a choice this stage does not record is an error, not something to ignore,
    because silently accepting an unrecognised key would let a sensitivity run appear to vary a
    choice it never actually touched.
    """
    if not overrides:
        return {}
    unknown = sorted(set(overrides) - OVERRIDABLE_CHOICES)
    if unknown:
        raise ValueError(
            f"s06_analyze: override(s) {unknown} name a choice this stage does not record; "
            f"known choices are {sorted(OVERRIDABLE_CHOICES)}. Silently accepting an unknown "
            "override key would let a sensitivity run appear to vary something it never touched."
        )
    return dict(overrides)


def _forced_clause(forced: bool) -> str:
    """A rationale clause noting a choice's level was forced rather than selected, or ``""``."""
    if not forced:
        return ""
    return (
        " This run forced this choice's level rather than selecting it, per an override "
        "supplied by the sensitivity stage."
    )


# --------------------------------------------------------------------------------------
# normalization
# --------------------------------------------------------------------------------------


def _normalize(values: pd.Series, method: str, *, invert: bool = False) -> pd.Series:
    """Rescale ``values`` onto a common footing so it can be combined with another column.

    Three methods are supported because the choice changes the ranking and is recorded
    as a :class:`~beacon.manifest.Choice` rather than hard-coded: ``"min_max"`` rescales
    to ``[0, 1]`` and preserves the shape of the distribution; ``"percentile_rank"``
    keeps only the order, which trades shape for robustness to outliers; ``"z_score"``
    centers on the mean in units of standard deviation, which is unbounded but treats
    every column as equally spread by construction. ``invert=True`` negates the values
    before scaling, which is how a "lower is worse" column such as elevation is turned
    into a "higher is worse" susceptibility signal without a second code path: negating
    first and then applying the same three formulas keeps the inversion consistent
    across whichever method is chosen.

    A column with no variation (every value equal) carries no information to rank on,
    so it is given the neutral value halfway through the method's own range (``0.5``
    for ``min_max`` and ``percentile_rank``, ``0.0`` for ``z_score``) rather than
    raising or dividing by zero. A constant term shifts every unit's combined score by
    the same amount and therefore cannot change a ranking, which is the correct effect
    for a column that cannot discriminate between units.
    """
    if method not in NORMALIZATION_METHODS:
        raise ValueError(
            f"unknown normalization method {method!r}; choose one of {NORMALIZATION_METHODS}"
        )
    v = values.astype(float)
    if invert:
        v = -v
    if method == "min_max":
        lo, hi = float(v.min()), float(v.max())
        span = hi - lo
        if span == 0:
            return pd.Series(0.5, index=v.index)
        return (v - lo) / span
    if method == "percentile_rank":
        if v.nunique(dropna=True) <= 1:
            return pd.Series(0.5, index=v.index)
        return v.rank(method="average", pct=True)
    # z_score. ddof=0 (population standard deviation) is used deliberately so a
    # single-unit or constant column yields a well-defined 0.0 rather than the NaN
    # that pandas' default ddof=1 sample standard deviation would produce.
    mean = float(v.mean())
    std = float(v.std(ddof=0))
    if std == 0:
        return pd.Series(0.0, index=v.index)
    return (v - mean) / std


# --------------------------------------------------------------------------------------
# the four definitions
# --------------------------------------------------------------------------------------


def _physical_flood_exposure(work: pd.DataFrame, method: str, combiner: str) -> pd.Series:
    """Combine the mapped flood zone share with a low-elevation susceptibility signal.

    A tract's mapped flood zone share undercounts exposure on its own: FEMA's Special
    Flood Hazard Areas are keyed to riverine and coastal flooding from a mapped base
    flood, and are known to miss pluvial (rainfall-driven) flooding in tracts that sit
    low relative to their surroundings but outside any mapped zone. Elevation is read
    as a complementary, physically motivated signal rather than discarded once a
    mapped share exists.

    The two normalized signals are combined with ``combiner``, which is itself a
    recorded Choice (``physical_exposure_combiner``). The default, ``"max"``, treats a
    tract as exposed if either signal indicates risk: an "or" across two imperfect
    proxies for the same underlying hazard. ``"mean"`` is the recorded alternative; it
    would let a low mapped share pull down a genuinely low elevation's contribution,
    understating exposure in the low-lying tracts pluvial flooding affects.
    """
    mapped_share = _normalize(work[FLOOD_EXPOSURE_COL], method)
    low_elevation = _normalize(work[resolve_elevation_column(work)], method, invert=True)
    both = pd.concat([mapped_share, low_elevation], axis=1)
    if combiner == "max":
        return both.max(axis=1)
    if combiner == "mean":
        return both.mean(axis=1)
    raise ValueError(f"unknown physical exposure combiner {combiner!r}; choose 'max' or 'mean'")


def _social_vulnerability_first(work: pd.DataFrame, method: str, combiner: str) -> pd.Series:
    """Score = physical flood exposure multiplied by normalized social vulnerability.

    The product of two values on ``[0, 1]`` is itself on ``[0, 1]`` and requires both
    factors to be reasonably large to be large itself: a tract with high exposure and
    zero vulnerability, or the reverse, scores low. That "and" behaviour is the gate the
    definition's name refers to. An average would instead reward either factor alone,
    which is a materially different definition of "at risk" (closer to the equal
    weighted composite below) and not what "exposure gated on vulnerability" means.
    """
    exposure = _physical_flood_exposure(work, method, combiner)
    vulnerability = _normalize(work[SOCIAL_VULNERABILITY_COL], method)
    return exposure * vulnerability


def _economic_loss_first(work: pd.DataFrame) -> pd.Series:
    """Score = expected annual loss, in raw dollars.

    Nothing is combined here, so there is nothing to put on a common scale: raw
    dollars rank identically to any monotonic rescaling of them, and reporting the
    dollar figure directly in :attr:`~beacon.stages.contracts.Ranking.scores` is more
    directly meaningful to a reader than an abstract index built from a single input.
    """
    return work[ECONOMIC_LOSS_COL].astype(float)


def _equal_weighted_composite(work: pd.DataFrame, method: str) -> pd.Series:
    """Score = the unweighted average of normalized vulnerability and normalized loss.

    This is the naive default: the definition an analyst reaches for first, precisely
    because it does not require anyone to argue about which of the two matters more.
    Both inputs are normalized first for the reason explained in the module docstring:
    without it, expected annual loss in dollars would swamp a percentile in ``[0, 1]``
    regardless of the 0.5/0.5 weight nominally applied.
    """
    vulnerability = _normalize(work[SOCIAL_VULNERABILITY_COL], method)
    loss = _normalize(work[ECONOMIC_LOSS_COL], method)
    return 0.5 * vulnerability + 0.5 * loss


def _stakeholder_weighted(
    work: pd.DataFrame, method: str, weights: dict[str, float]
) -> pd.Series:
    """Score = a differentially weighted average of normalized vulnerability and loss.

    Structurally identical to :func:`_equal_weighted_composite`, with ``weights``
    replacing the fixed 0.5/0.5 split. See the ``stakeholder_weighting`` Choice
    recorded in :func:`run` for what ``weights`` holds in this module and, more
    importantly, for what it is not: an elicited community or stakeholder preference.
    """
    vulnerability = _normalize(work[SOCIAL_VULNERABILITY_COL], method)
    loss = _normalize(work[ECONOMIC_LOSS_COL], method)
    return weights["social_vulnerability"] * vulnerability + weights["economic_loss"] * loss


def _rank(scores: pd.Series, k: int) -> tuple[dict[str, float], list[str]]:
    """Turn a score series into a scores dict and a deterministic top-k list.

    Ties are broken by unit identifier, ascending, matching the tie-break
    :func:`beacon.analysis.tradeoff.weight_sweep` uses for the same reason: a ranking
    built from the same input twice must select the same top-k both times, rather than
    depending on whatever order a sort happened to leave equal-scoring units in.
    """
    scores_dict = {str(uid): float(value) for uid, value in scores.items()}
    ordered = sorted(scores_dict, key=lambda uid: (-scores_dict[uid], uid))
    return scores_dict, ordered[:k]


# --------------------------------------------------------------------------------------
# what the four rankings agree on, and what they do not
# --------------------------------------------------------------------------------------


def robust_core_of(rankings: list[Ranking]) -> list[str]:
    """Units in the top-k of every ranking: the part of the answer no choice decided.

    Whichever of the four definitions of "at risk" an operator ends up trusting most,
    a unit in the robust core was already there, so it is the part of the analysis
    worth acting on before any of the four contested choices above is resolved. Order
    follows first appearance across ``rankings`` so the result reads deterministically
    rather than depending on set-iteration order, which Python does not guarantee
    across runs for non-trivial key types.
    """
    if not rankings:
        return []
    top_k_sets = [set(r.top_k) for r in rankings]
    core = set.intersection(*top_k_sets)
    seen_order = list(dict.fromkeys(uid for r in rankings for uid in r.top_k))
    return [uid for uid in seen_order if uid in core]


def exactly_one_of(rankings: list[Ranking]) -> list[str]:
    """Units in the top-k of exactly one ranking: the converse of the robust core.

    Where the robust core is the part of the answer no contested choice decided, this
    set is the opposite extreme: units that appear only because of one specific
    definition and would drop out of the priority set under every other reading of "at
    risk" on offer here. They are worth reporting on their own because, read out of
    context, a unit in one definition's top-k looks exactly like a unit in the robust
    core; only comparing across all four rankings shows it is not.
    """
    if not rankings:
        return []
    counts: dict[str, int] = {}
    seen_order: list[str] = []
    for ranking in rankings:
        for uid in ranking.top_k:
            if uid not in counts:
                seen_order.append(uid)
            counts[uid] = counts.get(uid, 0) + 1
    return [uid for uid in seen_order if counts[uid] == 1]


def pairwise_overlap(rankings: list[Ranking]) -> dict[str, dict[str, int]]:
    """Size of the top-k intersection between every pair of rankings, as a nested table.

    ``overlap[a][b]`` is the count of unit identifiers appearing in both ranking
    ``a``'s and ranking ``b``'s ``top_k`` list. The table is symmetric by construction
    (``overlap[a][b] == overlap[b][a]``), and every diagonal entry equals that
    ranking's own top-k size, because a set always fully overlaps itself.

    This is a plain intersection count rather than a Jaccard index, deliberately:
    every ranking passed in here is built with the same k, so the union-based
    denominator a Jaccard index would divide by is the same algebraic function of the
    intersection for every off-diagonal cell (``union = 2k - intersection`` whenever
    both sets have size k). Dividing by it rescales the whole table by a relationship
    a reader would have to look up to undo, without changing which pairs of
    definitions agree more or less than which other pairs; the raw count says the same
    thing more directly.
    """
    top_k_sets = {r.definition: set(r.top_k) for r in rankings}
    return {
        a: {b: len(set_a & set_b) for b, set_b in top_k_sets.items()}
        for a, set_a in top_k_sets.items()
    }


# --------------------------------------------------------------------------------------
# the stage entry point
# --------------------------------------------------------------------------------------


def run(
    state: State,
    frame: Frame,
    manifest: Manifest,
    *,
    top_k: int = DEFAULT_TOP_K,
    overrides: dict[str, Any] | None = None,
) -> Analysis:
    """Produce one ranking per definition of "at risk", plus what they agree on.

    See the module docstring for the four definitions, why each column is normalized
    before being combined, and where the robust core's converse and the trade-off
    summary are reported given that :class:`~beacon.stages.contracts.Analysis` carries
    only ``rankings`` and ``robust_core``. See its "Overriding a recorded choice" section for
    ``overrides``.

    Every recorded :class:`~beacon.manifest.Choice` below is settled by
    ``Settlement.DEFAULT``: nothing about this run had an operator or a prior
    measurement to settle it, so a reasonable default was applied and reported as
    exactly that, a default, with its alternatives attached so a later stage can vary
    it and measure how far the rankings move.
    """
    overrides = _validate_overrides(overrides)

    taken_top_k = overrides.get("top_k", top_k)
    if taken_top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {taken_top_k}")

    units = state.units
    _require_columns(units, REQUIRED_COLUMNS)
    ids = _unit_ids(units)
    _check_unique_ids(ids)

    # The elevation column is carried by its resolved name rather than by REQUIRED_COLUMNS,
    # since its full name encodes the statistic the alignment stage took. Subsetting to the
    # exact-match list alone would drop it here and the failure would surface much later, in
    # a normalization, pointing at arithmetic rather than at the missing column.
    carried = (*REQUIRED_COLUMNS, resolve_elevation_column(units))
    work = pd.DataFrame({col: units[col].to_numpy() for col in carried}, index=ids)

    manifest.note(
        f"analyze: scoring {len(work)} unit(s) for {frame.hazard or 'the hazard'} risk in "
        f"{frame.region or 'the study region'} under four competing definitions of "
        '"at risk".'
    )

    taken_method = overrides.get("normalization_method", DEFAULT_NORMALIZATION)
    normalization_choice = manifest.record_choice(
        Choice(
            stage="analyze",
            name="normalization_method",
            taken=taken_method,
            alternatives=[m for m in NORMALIZATION_METHODS if m != taken_method],
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.DEFAULT,
            rationale=(
                f"taken here: {taken_method!r}. min-max rescaling puts a dollar figure "
                "(EAL_VALT) and a percentile (RPL_THEMES) on the same footing before they are "
                "combined; without it the larger-magnitude variable would decide every "
                "composite regardless of the weight nominally applied to it. min-max is this "
                "stage's own default over percentile_rank and z_score because it stays within "
                "an interpretable [0, 1] range and preserves the shape of the underlying "
                "distribution rather than collapsing it to pure order; percentile_rank trades "
                "that shape for robustness to outliers, and z_score is unbounded but treats "
                "every column as equally spread by construction. No standard settles this "
                "choice, so it is recorded with its alternatives for the measurement stage to "
                "vary." + _forced_clause("normalization_method" in overrides)
            ),
        )
    )
    method = normalization_choice.taken

    taken_combiner = overrides.get("physical_exposure_combiner", DEFAULT_EXPOSURE_COMBINER)
    if taken_combiner == "max":
        _combiner_takes = (
            "The social-vulnerability-first definition's exposure term takes the maximum of "
            "the normalized mapped flood zone share and a normalized low-elevation "
            "susceptibility signal, so a tract counts as exposed if either signal indicates "
            "risk."
        )
    else:
        _combiner_takes = (
            "The social-vulnerability-first definition's exposure term takes the mean of the "
            "normalized mapped flood zone share and a normalized low-elevation susceptibility "
            "signal, so a low reading on either signal pulls a tract's exposure down even when "
            "the other signal is high."
        )
    combiner_choice = manifest.record_choice(
        Choice(
            stage="analyze",
            name="physical_exposure_combiner",
            taken=taken_combiner,
            alternatives=[c for c in EXPOSURE_COMBINERS if c != taken_combiner],
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.DEFAULT,
            rationale=(
                f"taken here: {taken_combiner!r}. {_combiner_takes} Mapped Special Flood "
                "Hazard Areas are known to miss pluvial flooding outside the mapped base "
                "flood, which is why elevation is read as a complementary signal rather than "
                "discarded once a flood zone share exists: max treats either signal alone as "
                "sufficient evidence of exposure, while mean lets a low reading on one pull "
                "the other's contribution down, understating exposure for exactly the tracts "
                "the complementary signal exists to catch."
                + _forced_clause("physical_exposure_combiner" in overrides)
            ),
        )
    )
    combiner = combiner_choice.taken

    weight_candidates = [
        dict(DEFAULT_STAKEHOLDER_WEIGHTS), *(dict(w) for w in STAKEHOLDER_WEIGHT_ALTERNATIVES)
    ]
    taken_weights = overrides.get("stakeholder_weighting", dict(DEFAULT_STAKEHOLDER_WEIGHTS))
    weighting_choice = manifest.record_choice(
        Choice(
            stage="analyze",
            name="stakeholder_weighting",
            taken=taken_weights,
            alternatives=[w for w in weight_candidates if w != taken_weights],
            kind=ChoiceKind.VALUE,
            settled_by=Settlement.DEFAULT,
            rationale=(
                f"taken here: {taken_weights['social_vulnerability']:g} social vulnerability / "
                f"{taken_weights['economic_loss']:g} economic loss. Illustrative weighting "
                "only; when it takes this module's own default (0.7 / 0.3) it is in the style "
                "of an equity-oriented emergency management office that would weight chronic "
                "vulnerability above one-time dollar losses. None of the weightings offered "
                "here, taken or alternative, were elicited from any community, agency, or "
                "stakeholder group. They exist to demonstrate that a differential weighting "
                "moves the ranking, not to represent anyone's actual priorities. A real "
                "deployment must replace them with an elicited weighting, or route the choice "
                "to a person (Settlement.HUMAN), rather than reuse any of these defaults."
                + _forced_clause("stakeholder_weighting" in overrides)
            ),
        )
    )
    weights = weighting_choice.taken

    top_k_choice = manifest.record_choice(
        Choice(
            stage="analyze",
            name="top_k",
            taken=taken_top_k,
            alternatives=[v for v in TOP_K_ALTERNATIVES if v != taken_top_k],
            kind=ChoiceKind.TECHNICAL,
            settled_by=Settlement.DEFAULT,
            rationale=(
                f"k={taken_top_k} was applied as a demonstration-scale budget with no "
                "operator-supplied figure available. A top-20 and a top-50 can select "
                "different robust cores from the same four rankings, so k is recorded "
                "with alternatives rather than treated as a fixed constant."
                + _forced_clause("top_k" in overrides)
            ),
        )
    )
    k = top_k_choice.taken

    scored: dict[str, pd.Series] = {
        "social_vulnerability_first": _social_vulnerability_first(work, method, combiner),
        "economic_loss_first": _economic_loss_first(work),
        "equal_weighted_composite": _equal_weighted_composite(work, method),
        "stakeholder_weighted": _stakeholder_weighted(work, method, weights),
    }

    rankings: list[Ranking] = []
    for name, score in scored.items():
        scores_dict, top = _rank(score, k)
        rankings.append(Ranking(definition=name, scores=scores_dict, top_k=top))

    core = robust_core_of(rankings)
    singleton = exactly_one_of(rankings)
    manifest.note(
        f"analyze: robust core has {len(core)} unit(s) at k={k} across all four "
        f"definitions; {len(singleton)} unit(s) appear in exactly one definition's "
        f"top-{k} and are artefacts of that definition's choice alone."
    )

    candidates = {
        uid: {"social_vulnerability": float(vuln_raw), "economic_loss": float(loss_raw)}
        for uid, vuln_raw, loss_raw in zip(
            work.index, work[SOCIAL_VULNERABILITY_COL], work[ECONOMIC_LOSS_COL]
        )
    }
    sweep = weight_sweep(
        candidates,
        {"social_vulnerability": "max", "economic_loss": "max"},
        budget_k=k,
    )
    tradeoff = stability(sweep)
    manifest.note(
        "analyze: trade-off sweep of social_vulnerability against economic_loss at "
        f"k={k}: {len(tradeoff['invariant_set'])} invariant unit(s), "
        f"{len(tradeoff['contested_set'])} contested unit(s), "
        f"{len(tradeoff['switch_points'])} switch point(s) across the sweep."
    )

    return Analysis(rankings=rankings, robust_core=core)
