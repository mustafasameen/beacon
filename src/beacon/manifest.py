"""The run record: every fetch that was attempted and every choice that was made.

Two ideas carry the rest of the system.

**Fail closed.** A run whose required sources did not arrive is not a run with slightly
worse data; it is a run whose answer cannot be attributed. :meth:`Manifest.require_complete`
raises rather than letting a partial result be read as a whole one.

**A choice is data.** Any point where the analysis could have done something else is
recorded with the alternatives it did not take, so the run can afterwards be replayed
under those alternatives and measure how far the answer moves. A choice that is never
recorded cannot be varied, and so is invisible to the sensitivity analysis. This is the
single most common way an audit understates its own uncertainty.
"""

from __future__ import annotations

import json
import platform
import sys
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from beacon.errors import ManifestIncomplete


class ChoiceKind(str, Enum):
    """How a choice can legitimately be settled.

    The distinction is between what a rule can decide and what only a person can, and it
    is what the routing gate acts on. It follows the standard separation in sensitivity
    auditing between the parts of a model that are mechanisable and the parts that encode
    a position about what matters.
    """

    #: A published standard, a specification, or a documented convention settles it.
    #: Example: a GeoJSON payload is WGS84 by specification, so its CRS is not a choice.
    RULE = "rule"

    #: Technically contested. Experts disagree, but evidence could in principle settle it,
    #: and measurement is informative. Example: which join predicate relates a raster
    #: hazard surface to tract polygons.
    TECHNICAL = "technical"

    #: Value-laden. No measurement settles it because it encodes what the user is trying
    #: to protect. Example: whether to weight immediate life safety above long-term
    #: recovery. These are escalated, never defaulted silently.
    VALUE = "value"


class Settlement(str, Enum):
    """Who or what actually settled a choice in this run."""

    RULE = "rule"
    MEASUREMENT = "measurement"
    HUMAN = "human"
    #: Nothing settled it. A default was applied. Always reported.
    DEFAULT = "default"


@dataclass
class Fetch:
    """One attempt to acquire one source."""

    source: str
    url: str
    ok: bool
    seconds: float
    http_status: int | None = None
    #: What the body actually parsed as, not what the status code implied. Several public
    #: endpoints answer an unauthenticated or malformed request with HTTP 200 and an HTML
    #: error page, which a status-code-only check records as a success.
    body_type: str | None = None
    n_records: int | None = None
    from_cache: bool = False
    #: Age of the cached payload when it was reused, in seconds. Set only on a cache hit.
    #: Recorded because "served from cache" is not one claim but two: a payload minutes old
    #: from an annual-release dataset and one from last season are different results, and a
    #: reader cannot tell them apart from the flag alone.
    cache_age_seconds: float | None = None
    attempts: int = 1
    error: str | None = None
    #: Set when the source is not essential and the run may proceed without it.
    optional: bool = False
    #: Set when a later attempt recovered everything this one failed to get. The attempt is
    #: kept rather than deleted, because how often an endpoint fails is itself a result the
    #: paper reports, but a recovered attempt does not block the run. A run that says
    #: "incomplete" while holding complete data trains everyone to ignore the flag.
    recovered: bool = False


@dataclass
class Choice:
    """One point where the analysis could have done something else.

    ``alternatives`` is the reason this class exists. A choice recorded without its
    alternatives tells a reader what happened but gives the sensitivity stage nothing to
    vary, so the choice silently drops out of the uncertainty estimate.
    """

    stage: str
    name: str
    taken: Any
    alternatives: list[Any]
    kind: ChoiceKind
    settled_by: Settlement
    rationale: str
    #: The decision as a question a non-specialist would recognise, written by whoever recorded
    #: the choice. ``name`` is an identifier the code needs; this is what a person reads. Empty
    #: when nobody wrote one, in which case a reader falls back to the identifier and sees
    #: something like "loss_weight", which is nobody's idea of a question.
    question: str = ""
    #: What a person actually said, when what they said was not one of the options offered.
    #: The options exist so the answer is a value the analysis can bind and the sweep can vary,
    #: and a sentence is not that -- but discarding the sentence would mean a person answered
    #: and the run has no record of it. So the value taken falls back to the recommendation and
    #: their words are kept here, where the report and the agent can both read them.
    said: str = ""
    #: The label of the automatic answerer that picked this value in place of a person, such as
    #: ``batch-default``. Empty when a person settled it (``settled_by`` says so), when nobody
    #: was asked, and when nothing recorded who answered.
    answered_by: str = ""
    #: Populated by the measurement stage: how far the priority set moves when this
    #: choice alone is varied, and how far it moves including its interactions.
    first_order: float | None = None
    total_effect: float | None = None
    #: Movement of the priority set when this choice alone varies, in the noise floor's units.
    #: This is what the routing gate compares against the floor.
    movement: float | None = None
    #: The family of the run's evidence file this choice belongs to, when the agent said so
    #: (``record_choice``'s ``evidence_family``). ``None`` is the ordinary case, and every run
    #: that has no evidence file.
    evidence_family: str | None = None
    #: How each value of this choice maps to the evidence library's name for it within the family,
    #: or to ``None`` when the library has no counterpart. Keyed by the value as text (see
    #: :func:`beacon.agent.evidence.spell`). Set exactly when ``evidence_family`` is.
    library_alternatives: dict[str, str | None] | None = None

    def __post_init__(self) -> None:
        if not self.alternatives:
            raise ValueError(
                f"choice {self.stage}.{self.name!r} recorded with no alternatives; "
                "a choice with no stated alternatives cannot be varied and will be "
                "invisible to the sensitivity analysis"
            )
        if self.kind is ChoiceKind.VALUE and self.settled_by is Settlement.MEASUREMENT:
            raise ValueError(
                f"choice {self.stage}.{self.name!r} is value-laden and cannot be settled "
                "by measurement; route it to a person or record it as a default"
            )


def _choice_record(choice: Choice) -> dict[str, Any]:
    """One choice as the manifest writes it. The evidence tags appear only when they are set."""
    record = {**asdict(choice), "kind": choice.kind.value, "settled_by": choice.settled_by.value}
    if record.get("evidence_family") is None:
        record.pop("evidence_family", None)
    if record.get("library_alternatives") is None:
        record.pop("library_alternatives", None)
    return record


#: The prefix ``ask_person`` uses when the agent gives it no name of its own.
_ASKED_PREFIX = "asked_"


@dataclass
class Manifest:
    """The complete record of one run."""

    prompt: str
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    fetches: list[Fetch] = field(default_factory=list)
    choices: list[Choice] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: Stage the run halted at, if it halted. ``None`` means it was never interrupted.
    stopped_at: str | None = None
    #: Set by the OUTPUTS stage once a priority set has actually been produced.
    delivered: bool = False
    environment: dict[str, str] = field(
        default_factory=lambda: {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        }
    )
    #: The date (ISO) the run answers as of, when its request set one. A source that filters by
    #: date reads it from here (see :mod:`beacon.sources.as_of`). ``None`` is the ordinary case.
    as_of: str | None = None
    #: What each as-of filter removed, one entry per page fetched: the source, the date fields
    #: read, and the records seen, kept and removed. Empty without an as-of date.
    as_of_filters: list[dict[str, Any]] = field(default_factory=list)
    #: The evidence file the run was shown (absolute path) and the MD5 of its bytes. ``None`` for
    #: a run that had none, which is every run outside the evidence comparison.
    evidence_path: str | None = None
    evidence_md5: str | None = None
    #: Whether replaying the delivered analysis at its own taken values reproduced the delivered
    #: answer (:class:`beacon.agent.replay.ReplayEquality`, as a dict), set by verification. ``None``
    #: when it was not checked, which includes every record written before it existed.
    replay_equality: dict[str, Any] | None = None

    # -- recording ---------------------------------------------------------------

    def record_fetch(self, fetch: Fetch) -> Fetch:
        self.fetches.append(fetch)
        return fetch

    def record_choice(self, choice: Choice) -> Choice:
        """Record a decision, collapsing a re-record of one already here.

        Two names for one decision is the common way this goes wrong: ``ask_person`` records
        the answer under a name derived from the question, the analysis binds it under the name
        the code uses, and the agent -- told by the binding gate that something it recorded was
        never read -- records it again. Appended blindly, that is two factors in the sweep for
        one decision, so the design doubles and every effect is reported against a partner that
        is really itself.

        Same stage, same value taken, same alternatives means the same decision. The later name
        wins, because that is the one the code binds, and the merge is noted rather than done
        quietly.
        """
        def same_decision(existing: Choice) -> bool:
            """One of the pair must be an ``ask_person`` slug, and only one.

            Value-and-alternatives alone is too loose: two unrelated decisions can share both
            (a pair of yes/no calls, two weights that happen to sit at the same number), and
            merging those would lose a real factor -- worse than the duplicate it fixes. The
            case actually seen is narrow and recognisable, so match it and nothing else.
            """
            slugged = existing.name.startswith(_ASKED_PREFIX), choice.name.startswith(
                _ASKED_PREFIX
            )
            if slugged[0] == slugged[1]:
                return False
            return (
                existing.stage == choice.stage
                and str(existing.taken) == str(choice.taken)
                and {str(a) for a in existing.alternatives}
                == {str(a) for a in choice.alternatives}
            )

        for index, existing in enumerate(self.choices):
            if existing.name == choice.name or same_decision(existing):
                if existing.name != choice.name:
                    self.notes.append(
                        f"choice: {choice.name!r} is the same decision as {existing.name!r} "
                        f"(same value and alternatives) -- kept as {choice.name!r}, "
                        "counted once"
                    )
                # Keep the name the code binds, but never lose what a person decided. The later
                # record is the agent's own, which says nobody was asked; taking it wholesale
                # erased the answer a planner had just given and left the run reporting its own
                # default. Taking only its settlement kept the person's name on the agent's
                # value. So the person's whole answer stands, and an attempt to change it is
                # noted rather than applied.
                #
                # That holds against a second record that is itself labelled as a person's, too.
                # The first answer a person gave to a choice is final within a run: a later
                # record by a person is rejected and the rejection is recorded, because
                # replacing it would leave the record saying a person chose something other than
                # what they first answered. No path in the code revises an answer (the
                # ``ask_person`` tool declines to ask a settled choice again, and the post-run
                # questions only reach choices still routed to a person), so there is no
                # exception to make here; a revision would need its own explicit path.
                if existing.settled_by is Settlement.HUMAN:
                    attempted = choice
                    choice = replace(existing, name=choice.name)
                    differs = (
                        str(attempted.taken) != str(existing.taken)
                        or {str(a) for a in attempted.alternatives}
                        != {str(a) for a in existing.alternatives}
                        or attempted.kind is not existing.kind
                    )
                    if attempted.settled_by is Settlement.HUMAN:
                        self.notes.append(
                            f"choice: {choice.name!r} was settled by a person as "
                            f"{existing.taken!r}; a second record by a person "
                            + (
                                f"({attempted.taken!r}, {attempted.kind.value}, alternatives "
                                f"{attempted.alternatives!r}) was rejected"
                                if differs else "with the same answer was ignored"
                            )
                            + ": the first answer is final within a run"
                        )
                    elif differs:
                        self.notes.append(
                            f"choice: {choice.name!r} was settled by a person as "
                            f"{existing.taken!r}; recording it as {attempted.taken!r} "
                            f"({attempted.kind.value}, alternatives {attempted.alternatives!r}) "
                            "was not applied, and the person's answer stands"
                        )
                # An automatic answer is kept the same way when the same value is recorded again
                # without it, so the record still says who picked the value.
                if (
                    existing.answered_by
                    and not choice.answered_by
                    and choice.settled_by is not Settlement.HUMAN
                    and str(choice.taken) == str(existing.taken)
                ):
                    choice = replace(choice, answered_by=existing.answered_by)
                self.choices[index] = choice
                return choice

        self.choices.append(choice)
        return choice

    def mark_recovered(self, source: str) -> int:
        """Mark this source's failed attempts as recovered, returning how many were marked.

        Called by a stage that retried and got everything. The failures stay in the record and
        stay visible in the fetch table; they simply stop blocking completion.
        """
        marked = 0
        for fetch in self.fetches:
            if fetch.source == source and not fetch.ok and not fetch.recovered:
                fetch.recovered = True
                marked += 1
        return marked

    def note(self, message: str) -> None:
        self.notes.append(message)

    # -- reading -----------------------------------------------------------------

    @property
    def failures(self) -> list[Fetch]:
        """Required fetches that did not succeed."""
        return [f for f in self.fetches if not f.ok and not f.optional and not f.recovered]

    @property
    def sources_complete(self) -> bool:
        """True when every required source arrived.

        This says nothing about whether the run finished. A run that halted at the first
        stage has attempted no fetches, so it has no failures and this is vacuously true.
        Use :attr:`status` for anything a person will read.
        """
        return not self.failures

    @property
    def status(self) -> str:
        """One line a reader can act on, which ``sources_complete`` alone is not.

        A run that stalled before fetching anything has no failures yet, so a bare
        "complete: yes" would be misleading. This checks ``stopped_at`` and ``delivered`` too.
        """
        if self.stopped_at is not None:
            return f"halted at {self.stopped_at}"
        if not self.sources_complete:
            n = len(self.failures)
            return f"incomplete: {n} required source{'s' if n != 1 else ''} missing"
        if not self.delivered:
            return "incomplete: no priority set was produced"
        return "delivered"

    def require_complete(self) -> None:
        """Raise unless every required source arrived.

        Called before a priority set is returned. Without this check, a result with
        missing sources still looks whole to whoever reads it next.
        """
        if self.failures:
            detail = "; ".join(f"{f.source}: {f.error or 'failed'}" for f in self.failures)
            raise ManifestIncomplete(
                f"run {self.run_id} is missing {len(self.failures)} required source(s): {detail}"
            )

    def choices_of_kind(self, kind: ChoiceKind) -> list[Choice]:
        return [c for c in self.choices if c.kind is kind]

    @property
    def escalated(self) -> list[Choice]:
        """Choices that were put to a person."""
        return [c for c in self.choices if c.settled_by is Settlement.HUMAN]

    @property
    def defaulted(self) -> list[Choice]:
        """Choices nothing settled. These are the quiet risk in any run."""
        return [c for c in self.choices if c.settled_by is Settlement.DEFAULT]

    # -- serialisation -----------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "prompt": self.prompt,
            "started_at": self.started_at,
            "environment": self.environment,
            "status": self.status,
            "sources_complete": self.sources_complete,
            "delivered": self.delivered,
            "stopped_at": self.stopped_at,
            "fetches": [asdict(f) for f in self.fetches],
            "choices": [_choice_record(c) for c in self.choices],
            "notes": self.notes,
            **(
                {"as_of": self.as_of, "as_of_filters": self.as_of_filters}
                if self.as_of
                else {}
            ),
            **(
                {"evidence_path": self.evidence_path, "evidence_md5": self.evidence_md5}
                if self.evidence_path
                else {}
            ),
            **({"replay_equality": self.replay_equality} if self.replay_equality else {}),
        }

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return path
