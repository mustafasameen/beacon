"""One thing the agent must settle before it may compute anything.

Design lineage: the enforcement half of designed Checkpoints 1 and 2.

`ask_person` was available and documented, the system prompt told the agent when to reach for it,
and on a run whose request said in as many words *"I have not decided how much more"* the agent
recorded a choice and carried on. It never asked. The gate caught the choice afterwards, so a
person was consulted -- but only once the whole analysis had been built on the agent's own guess
at the single parameter that, when measured, turned out to explain **all** of the variance in the
answer.

That is precisely the failure Su & Cardie (arXiv:2605.25284) report: models recognise ambiguity
when asked to judge it and still default to answering, and retrieved context makes them *less*
likely to ask, not more. This pipeline is retrieval-heavy. Asking politely in a prompt was never
going to work here, and every other rule that has held in this system holds because it is
enforced where the action happens rather than requested where the instructions are read.

So: before the first line of analysis code runs, the agent must state whether the request leaves
a value judgement open, and if it does, it must have asked. Not a suggestion -- ``run_code``
refuses until it has.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from beacon.agent.tools import ToolError, ToolSpec
from beacon.manifest import Manifest


@dataclass
class Preflight:
    """Whether the agent has said what the request leaves open, and asked about it."""

    declared: bool = False
    open_questions: list[str] = field(default_factory=list)
    asked: set[str] = field(default_factory=set)
    #: Declared questions ask_person refused to put to a person because they are about a
    #: technical or rule choice. They no longer block the analysis.
    refused: set[str] = field(default_factory=set)
    #: Choices a person answered in their own words that the agent has not yet bound to an
    #: alternative, as choice name -> their words. Nothing computes while one is waiting: the
    #: recommendation is not the answer, and a cell run now would be built on it.
    unbound: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "declared": self.declared,
            "open_questions": list(self.open_questions),
            "asked": sorted(self.asked),
            "refused": sorted(self.refused),
            "unbound": dict(self.unbound),
        }

    def restore(self, data: dict[str, Any]) -> None:
        """Put a saved state back in place. The same object, so tools holding it see it."""
        self.declared = bool(data.get("declared"))
        self.open_questions = [str(q) for q in data.get("open_questions") or []]
        self.asked = {str(q) for q in data.get("asked") or []}
        self.refused = {str(q) for q in data.get("refused") or []}
        self.unbound = {str(k): str(v) for k, v in dict(data.get("unbound") or {}).items()}

    @property
    def outstanding(self) -> list[str]:
        """Declared questions that have been neither put to anyone nor refused."""
        return [q for q in self.open_questions if q not in self.asked and q not in self.refused]

    def require_ready(self) -> None:
        """Raise unless the agent has declared, and asked about anything it declared."""
        if self.unbound:
            waiting = "; ".join(f"{name!r}: {words!r}" for name, words in self.unbound.items())
            raise ToolError(
                "A person answered in their own words, and you have not yet said what those "
                f"words mean for the analysis. Waiting: {waiting}. Call ask_person again with the "
                "same 'name' and 'bind_answer_to' set to the offered option their words mean, or "
                "to a new alternative that carries what they said. Nobody is asked again. Until "
                "you do, the recommendation is not the answer, and no code runs on it."
            )
        if not self.declared:
            raise ToolError(
                "Before running any analysis, call declare_open_questions. Say whether this "
                "request leaves a value judgement open -- something a reasonable analyst could "
                "settle differently and no measurement decides. If it does not, say so and "
                "carry on. This gates every run_code call, including a read-only look at the "
                "data: it is asked before you compute anything at all because a question raised "
                "afterwards is one a person answers about work already built on the other "
                "answer, and a declaration shaped by what you already saw is shaped by the very "
                "thing it is supposed to precede. It costs one call, once."
            )
        if self.outstanding:
            listed = "; ".join(self.outstanding)
            raise ToolError(
                f"You said this request leaves {len(self.outstanding)} judgement(s) open and "
                f"have not asked about them: {listed}. Put each one to a person with ask_person "
                "before you build an analysis that assumes an answer. If one of these was in "
                "fact settled by a question you already asked, name it in that call's "
                "also_settles rather than asking a person the same thing twice. If nobody is "
                "reachable, "
                "ask_person records that and your own recommendation stands -- but the question "
                "has to be asked."
            )


def make_declare_tool(preflight: Preflight, manifest: Manifest) -> ToolSpec:
    """Build ``declare_open_questions``: what this request does not settle, stated up front."""

    def handler(tool_input: dict[str, Any]) -> dict[str, Any]:
        if "has_open_questions" not in tool_input:
            raise ToolError(
                "declare_open_questions needs 'has_open_questions': true or false."
            )
        has_open = bool(tool_input["has_open_questions"])
        questions = tool_input.get("questions") or []
        # One question sent as a bare string is a list of one, not a list of its characters.
        # Iterating the string instead recorded a single question as 128 of them, one letter
        # each, and the count reached the manifest and the report as though it were real.
        if isinstance(questions, str):
            questions = [questions] if questions.strip() else []
        elif not isinstance(questions, list):
            raise ToolError(
                f"'questions' must be a list of question strings, or one string for a single "
                f"question; got {type(questions).__name__}."
            )
        if has_open and not questions:
            raise ToolError(
                "You said this request leaves something open but listed no questions. Name "
                "them: each one is something you are about to decide on a person's behalf."
            )
        if not has_open and questions:
            raise ToolError(
                "You listed questions but said nothing is open. If a reasonable analyst could "
                "settle these differently, this request leaves them open."
            )

        preflight.declared = True
        preflight.open_questions = [str(q) for q in questions]
        manifest.note(
            "preflight: "
            + (
                f"{len(preflight.open_questions)} open judgement(s) declared -- "
                + "; ".join(preflight.open_questions)
                if has_open
                else "the agent judged that this request settles its own value questions"
            )
        )
        return {
            "declared": True,
            "must_ask": preflight.open_questions,
            "note": (
                "Ask each of these with ask_person before running any analysis."
                if has_open
                else "Nothing to ask. You may run the analysis."
            ),
        }

    return ToolSpec(
        name="declare_open_questions",
        description=(
            "Say what this request does NOT settle, before you compute anything. Set "
            "'has_open_questions' to true and list them if a reasonable analyst could settle "
            "something differently and no measurement decides which -- how to weigh one "
            "objective against another, which population counts as at risk, what counts as the "
            "hazard. Set it to false if the request genuinely settles its own value questions. "
            "You must call this before run_code, and you must ask about anything you list. A "
            "judgement raised after the analysis is one a person answers about work already "
            "built on a different answer."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "has_open_questions": {
                    "type": "boolean",
                    "description": "Does this request leave a value judgement to someone else?",
                },
                "questions": {
                    "type": "array",
                    "description": (
                        "Each open judgement, as a question a non-specialist would recognise."
                    ),
                    "items": {"type": "string"},
                },
            },
            "required": ["has_open_questions"],
        },
        handler=handler,
    )
