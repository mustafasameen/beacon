"""Grading an agent-produced ranking with machinery the agent cannot reach.

There is no ground truth here and the tests do not pretend otherwise. What they check is that
the three claims verification makes -- how much each choice moved the answer, what survives every
configuration, and which questions reach a person -- are each derived from the sweep rather than
assumed, and that a missing measurement is reported as missing rather than filled in.
"""

from __future__ import annotations

import pytest

from beacon.agent.replay import ReplayResult, Sweep
from beacon.agent.verify import ASSUMED_FLOOR, one_at_a_time_slice, summarise, verify
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement


def _sweep(factor_names, design, selections, ok=None) -> Sweep:
    ok = [True] * len(design) if ok is None else ok
    import pandas as pd

    results = []
    for combo, sel, good in zip(design, selections, ok):
        ranking = (
            pd.DataFrame({"GEOID": list(sel), "score": range(len(sel), 0, -1)})
            if good
            else None
        )
        results.append(
            ReplayResult(
                assignment=dict(zip(factor_names, combo)), ranking=ranking, ok=good
            )
        )
    return Sweep(factor_names=list(factor_names), design=[list(d) for d in design], results=results)


def _manifest(*choices: Choice) -> Manifest:
    manifest = Manifest(run_id="t", prompt="t")
    for choice in choices:
        manifest.record_choice(choice)
    return manifest


def _choice(name, taken, alternatives, kind=ChoiceKind.VALUE) -> Choice:
    return Choice(
        stage="analyst",
        name=name,
        taken=taken,
        alternatives=list(alternatives),
        kind=kind,
        settled_by=Settlement.DEFAULT,
        rationale="test",
    )


def test_a_choice_that_reorders_everything_carries_the_variance():
    """One factor flips the whole set; it must own the variance, not share it."""
    sweep = _sweep(
        ["weight"],
        [(0.5,), (0.0,), (1.0,)],
        [["a", "b"], ["c", "d"], ["a", "b"]],
    )
    run = verify(sweep=sweep, manifest=_manifest(_choice("weight", 0.5, [0.0, 1.0])), k=2)

    effect = next(e for e in run.sensitivity.effects if e.choice == "weight")
    assert effect.total_effect > 0.0


def test_the_robust_core_is_what_survives_every_configuration():
    sweep = _sweep(
        ["weight"],
        [(0.5,), (0.0,), (1.0,)],
        [["a", "b"], ["a", "c"], ["a", "d"]],
    )
    run = verify(sweep=sweep, manifest=_manifest(_choice("weight", 0.5, [0.0, 1.0])), k=2)

    assert run.robust_core == ["a"]
    assert run.contested == ["b", "c", "d"]


def test_an_unmeasured_floor_is_reported_as_unmeasured():
    """A report must be able to say it compared against nothing, rather than implying a measure."""
    sweep = _sweep(["w"], [(1,), (2,)], [["a"], ["b"]])
    run = verify(sweep=sweep, manifest=_manifest(_choice("w", 1, [2])), k=1)

    assert run.floor_measured is False
    assert run.sensitivity.noise_floor == ASSUMED_FLOOR
    assert "ASSUMED, not measured" in summarise(run)


def test_a_measured_floor_is_used_and_said_to_be_measured():
    sweep = _sweep(["w"], [(1,), (2,)], [["a"], ["b"]])
    run = verify(
        sweep=sweep, manifest=_manifest(_choice("w", 1, [2])), k=1, noise_floor=0.6
    )

    assert run.floor_measured is True
    assert run.sensitivity.noise_floor == 0.6
    assert "measured" in summarise(run)


def test_a_failed_configuration_is_excluded_rather_than_scored_as_an_empty_set():
    """Scoring a crash as 'selected nothing' would make a broken alternative look dramatic."""
    sweep = _sweep(
        ["w"], [(1,), (2,), (3,)], [["a", "b"], [], ["a", "b"]], ok=[True, False, True]
    )
    run = verify(sweep=sweep, manifest=_manifest(_choice("w", 1, [2, 3])), k=2)

    assert run.failed_configurations == 1
    assert run.robust_core == ["a", "b"]


def test_every_configuration_failing_raises_rather_than_reporting_nothing():
    sweep = _sweep(["w"], [(1,), (2,)], [[], []], ok=[False, False])
    with pytest.raises(ValueError, match="every one of the 2 configurations failed"):
        verify(sweep=sweep, manifest=_manifest(_choice("w", 1, [2])), k=2)


def test_a_value_choice_reaches_a_person_and_carries_its_consequence():
    """The point of the chain: a value-laden choice becomes a question with real numbers."""
    sweep = _sweep(
        ["weight"],
        [(0.5,), (0.0,), (1.0,)],
        [["a", "b"], ["c", "d"], ["a", "e"]],
    )
    run = verify(sweep=sweep, manifest=_manifest(_choice("weight", 0.5, [0.0, 1.0])), k=2)

    assert [d.choice for d in run.escalations] == ["weight"]
    consequence = run.consequences["weight"]
    assert set(consequence.per_alternative) == {0.5, 0.0, 1.0}
    assert consequence.per_alternative[0.0] == ["c", "d"]


def test_a_consequence_missing_an_option_is_refused_rather_than_shown_partial():
    """A panel that quietly says less than it appears to is worse than no panel."""
    sweep = _sweep(["weight"], [(0.5,), (0.0,)], [["a"], ["b"]])
    # The choice lists an alternative the sweep never ran.
    run = verify(sweep=sweep, manifest=_manifest(_choice("weight", 0.5, [0.0, 9.9])), k=1)

    assert "weight" not in run.consequences


def test_the_slice_holds_other_factors_at_the_agents_own_values():
    """A person is asked 'if you change this one thing', not 'across every combination'."""
    sweep = _sweep(
        ["a", "b"],
        [("a0", "b0"), ("a0", "b1"), ("a1", "b0"), ("a1", "b1")],
        [["u1"], ["u2"], ["u3"], ["u4"]],
    )
    sliced, uncomputable = one_at_a_time_slice(sweep, "a", k=1)

    # b held at b0, its first (agent-chosen) level.
    assert sliced == {"a0": ["u1"], "a1": ["u3"]}
    assert uncomputable == []


def test_an_alternative_whose_analysis_crashed_is_uncomputable_not_empty():
    """The most misleading thing a question can say.

    A crashed replay has no priority set. Reported as an empty one, it renders as the option
    that removes every unit and adds none -- the most dramatic entry in the panel, describing
    something that never happened. This came from a real run: the agent recorded a sentence of
    advice as an alternative value, every configuration using it died multiplying a string by a
    float, and the panel presented that as the most consequential option available.
    """
    sweep = _sweep(
        ["weight"],
        [(0.5,), (0.3,), ("some prose the code cannot use",)],
        [["a", "b"], ["a", "c"], []],
        ok=[True, True, False],
    )
    run = verify(sweep=sweep, manifest=_manifest(
        _choice("weight", 0.5, [0.3, "some prose the code cannot use"])
    ), k=2)

    consequence = run.consequences["weight"]
    assert consequence.uncomputable == ["some prose the code cannot use"]
    assert "some prose the code cannot use" not in consequence.per_alternative
    assert set(consequence.per_alternative) == {0.5, 0.3}


def test_a_question_still_renders_when_one_alternative_could_not_be_computed():
    """Suppressing the whole panel would discard what was learned about the others."""
    from beacon.hitl import build_question
    from beacon.hitl.present import render_question
    from rich.console import Console

    sweep = _sweep(
        ["weight"],
        [(0.5,), (0.3,), ("prose",)],
        [["a", "b"], ["a", "c"], []],
        ok=[True, True, False],
    )
    manifest = _manifest(_choice("weight", 0.5, [0.3, "prose"]))
    run = verify(sweep=sweep, manifest=manifest, k=2)

    decision = run.escalations[0]
    choice = next(c for c in manifest.choices if c.name == "weight")
    question = build_question(decision, choice, run.sensitivity, run.consequences["weight"])

    console = Console(width=100, record=True)
    console.print(render_question(question, 1, 1))
    text = console.export_text()
    assert "could not be computed" in text
    assert "leaves (1): b" in text  # the computable alternative still reports its real effect


def test_selection_frequency_says_how_often_a_unit_is_chosen():
    """A binary core over many configurations says more about the design than the analysis.

    One configuration excluding a unit drops it from the intersection, so with a hundred-odd
    configurations an empty core is close to certain even when the answer is stable. The
    frequency is what a planner can act on: how often does this tract come up whatever we assume.
    """
    sweep = _sweep(
        ["w"],
        [(1,), (2,), (3,), (4,)],
        [["a", "b"], ["a", "b"], ["a", "b"], ["a", "c"]],
    )
    run = verify(sweep=sweep, manifest=_manifest(_choice("w", 1, [2, 3, 4])), k=2)

    assert run.robust_core == ["a"]          # only 'a' is in literally every one
    assert run.selection_frequency["a"] == 1.0
    assert run.selection_frequency["b"] == 0.75
    assert run.selected_at_least(0.75) == ["a", "b"]
    assert run.configurations == 4


def test_frequency_is_ordered_most_selected_first():
    sweep = _sweep(["w"], [(1,), (2,)], [["rare", "common"], ["common"]])
    run = verify(sweep=sweep, manifest=_manifest(_choice("w", 1, [2])), k=2)

    assert list(run.selection_frequency) == ["common", "rare"]


def test_a_total_sweep_failure_reports_the_actual_error():
    """Pointing at a stderr in a temporary directory is not a diagnosis.

    The first time this fired, the directory it pointed at had already been cleaned up and the
    cause had to be reconstructed from scratch.
    """
    sweep = _sweep(["w"], [(1,), (2,)], [[], []], ok=[False, False])
    sweep.results[0].stderr = "KeyError: no layer named 'nri'"

    with pytest.raises(ValueError, match="no layer named 'nri'"):
        verify(sweep=sweep, manifest=_manifest(_choice("w", 1, [2])), k=2)


# -- inert choices: a decomposition of zeroes is more often disconnected than robust --------


def _sweep_with(factor_names, design, top_ks):
    """A Sweep whose replays returned the given priority sets, in order."""
    import pandas as pd

    from beacon.agent.replay import ReplayResult, Sweep

    results = [
        ReplayResult(
            assignment=dict(zip(factor_names, combo)),
            ranking=pd.DataFrame({"unit": list(units), "score": range(len(units), 0, -1)}),
            ok=True,
        )
        for combo, units in zip(design, top_ks)
    ]
    return Sweep(factor_names=factor_names, design=design, results=results)


def test_a_choice_the_code_never_reads_is_reported_as_blocking():
    """Recorded, swept, and absent from the analysis: its zero effect measures nothing.

    Observed live on a hospital run: three of five choices were never bound through
    ``beacon_ws.choice``, including both answers a person had given at a checkpoint. The agent
    honoured those answers by hard-coding them, so the ranking was right and the alternative was
    unreplayable -- the consequence panel could no longer say what a different answer would do,
    and the decomposition reported 0.0000 for all five, which reads as robustness.
    """
    from beacon.agent.verify import inert_choices

    sweep = _sweep_with(["w"], [[0.3], [0.7]], [["a", "b"], ["a", "b"]])
    code = "x = 1\nbeacon_ws.save_result(frame, 'NAME', 'score', 'what', 'hospitals', geometry_from=None, headline='top units cluster in the highest-loss tracts')"

    findings = inert_choices(sweep, Manifest(run_id="t", prompt="p"), code, k=2)

    assert [f.severity for f in findings] == ["blocking"]
    assert "never reads it" in findings[0].message


def test_a_bound_choice_that_changes_nothing_is_only_a_warning():
    """Bound and inert is a legitimate robustness finding, or a degenerate branch. Say so."""
    from beacon.agent.verify import inert_choices

    sweep = _sweep_with(["w"], [[0.3], [0.7]], [["a", "b"], ["a", "b"]])
    code = "w = beacon_ws.choice('w', 0.3)\nif w > 0.5:\n    pass"

    findings = inert_choices(sweep, Manifest(run_id="t", prompt="p"), code, k=2)

    assert [f.severity for f in findings] == ["warning"]
    assert "identical answer" in findings[0].message


def test_a_choice_that_moves_the_answer_is_not_flagged():
    """Check the checker: an effective choice must produce no finding at all."""
    from beacon.agent.verify import inert_choices

    sweep = _sweep_with(["w"], [[0.3], [0.7]], [["a", "b"], ["c", "d"]])
    code = "w = beacon_ws.choice('w', 0.3)"

    assert inert_choices(sweep, Manifest(run_id="t", prompt="p"), code, k=2) == []


def test_a_dict_valued_choice_does_not_crash_the_consequence_slice():
    """A severity ranking is a mapping, and a mapping is not hashable.

    ``one_at_a_time_slice`` keyed its result by the level itself, so a choice whose value was
    ``{"VE": 5, "AE": 4}`` raised TypeError. A live run survived it only because the gate routed
    that choice to ``settle``; routed to ``ask`` it would have crashed after the analysis had
    already succeeded.
    """
    from beacon.agent.verify import one_at_a_time_slice

    sweep = _sweep_with(
        ["ranking"],
        [[{"VE": 5, "AE": 4}], [{"VE": 4, "AE": 5}]],
        [["a"], ["b"]],
    )

    sliced, uncomputable = one_at_a_time_slice(sweep, "ranking", k=1)

    assert len(sliced) == 2
    assert uncomputable == []


def test_a_screened_sweep_says_so_rather_than_implying_a_complete_product():
    """A decomposition over a screened design must not read like one over everything.

    Modrák (arXiv:2607.14623) argues a multiverse invites abdication of responsibility, and that
    its size is a weakness rather than an achievement. The honest version of a smaller multiverse
    says which choices were left out of it and what that costs -- here, that a pair interacting
    without either mattering alone would not have been seen.
    """
    from beacon.agent.verify import VerifiedRun
    from beacon.contracts import Sensitivity

    run = VerifiedRun(
        sensitivity=Sensitivity(noise_floor=0.5),
        decisions=[],
        consequences={},
        robust_core=["a"],
        contested=[],
        findings=[],
        k=1,
        floor_measured=True,
        failed_configurations=0,
        units_seen=["a"],
        selection_frequency={"a": 1.0},
        configurations=3,
        screened_out=["c0", "c1"],
    )

    text = summarise(run)

    assert "screened out" in text
    assert "c0, c1" in text
    assert "interaction" in text


# -- resolution: does the score actually distinguish the things it ranks? --------------------


def _ranking(scores):
    import pandas as pd

    return pd.DataFrame(
        {"unit": [f"u{i}" for i in range(len(scores))], "score": list(scores)}
    ).sort_values("score", ascending=False)


def test_a_ranking_with_far_fewer_scores_than_units_says_so():
    """115 Butte County schools carried 36 distinct scores: a tract ranking with facility names.

    Every school in a tract inherits that tract's hazard value, so the result separates them into
    as many groups as there are tracts, not as many places as there are schools.
    """
    from beacon.agent.verify import resolution_findings

    findings = resolution_findings(_ranking([1.0, 1.0, 1.0, 2.0, 2.0, 2.0]), k=2, unit_word="schools")

    assert any("distinct scores" in f.message for f in findings)
    assert any("schools" in f.message for f in findings)


def test_a_tie_across_the_priority_cut_is_blocking():
    """Membership decided by sort order rather than by the data is not a ranking.

    Ranks 19-22 of that run were four schools tied to the sixteenth decimal place in one tract.
    Two were inside the delivered top twenty and two were not. The robust core and every
    selection frequency inherit that.
    """
    from beacon.agent.verify import resolution_findings

    findings = resolution_findings(_ranking([5.0, 4.0, 4.0, 4.0, 1.0]), k=2, unit_word="schools")

    blocking = [f for f in findings if f.severity == "blocking"]
    assert blocking, "a tie spanning the cut must block"
    assert "sort order" in blocking[0].message


def test_a_ranking_that_genuinely_separates_its_units_is_not_flagged():
    """Check the checker: distinct scores and a clean cut produce nothing."""
    from beacon.agent.verify import resolution_findings

    assert resolution_findings(_ranking([5.0, 4.0, 3.0, 2.0, 1.0]), k=2, unit_word="tracts") == []


def test_resolution_findings_tolerate_a_missing_ranking():
    """verify() is called from paths that have no ranking to hand; it must not crash."""
    from beacon.agent.verify import resolution_findings

    assert resolution_findings(None, k=20) == []


# --------------------------------------------------------------------------------------
# A value choice that decides nothing on this data
# --------------------------------------------------------------------------------------


def test_a_value_choice_whose_alternatives_all_select_the_same_units_is_not_asked():
    """Asking spends the attention needed for the choices that do move the answer.

    The panel beside such a question would show 0 entering and 0 leaving on every row, which
    tells a person their answer cannot matter here. It is settled instead, with the basis saying
    so and recommending it be revisited on data where it does move.
    """
    choice = _choice("weighting", "equal", ["loss-first", "vulnerability-first"])
    sweep = _sweep(
        ["weighting"],
        [["equal"], ["loss-first"], ["vulnerability-first"]],
        [["a", "b"], ["a", "b"], ["a", "b"]],
    )

    run = verify(sweep=sweep, manifest=_manifest(choice), k=2, ranking=_ranking([2, 1]))

    assert "weighting" not in run.consequences
    routed = {d.choice: d for d in run.decisions}["weighting"]
    assert routed.route == "settle"
    assert "changes nothing" in routed.basis


def test_a_value_choice_that_does_move_the_answer_is_still_asked():
    """Check the checker: the same path must escalate when the alternatives disagree."""
    choice = _choice("weighting", "equal", ["loss-first", "vulnerability-first"])
    sweep = _sweep(
        ["weighting"],
        [["equal"], ["loss-first"], ["vulnerability-first"]],
        [["a", "b"], ["a", "c"], ["b", "c"]],
    )

    run = verify(sweep=sweep, manifest=_manifest(choice), k=2, ranking=_ranking([2, 1]))

    routed = {d.choice: d for d in run.decisions}["weighting"]
    assert routed.route == "ask"


def test_an_uncomputable_alternative_is_never_silently_settled():
    """"This option cannot be produced" is something a person should hear."""
    choice = _choice("weighting", "equal", ["loss-first", "vulnerability-first"])
    sweep = _sweep(
        ["weighting"],
        [["equal"], ["loss-first"], ["vulnerability-first"]],
        [["a", "b"], ["a", "b"], []],
        ok=[True, True, False],
    )

    run = verify(sweep=sweep, manifest=_manifest(choice), k=2, ranking=_ranking([2, 1]))

    routed = {d.choice: d for d in run.decisions}["weighting"]
    assert routed.route == "ask"


# --------------------------------------------------------------------------------------
# An answer that is a quantity
# --------------------------------------------------------------------------------------


def _number_sweep(factor_names, design, values) -> Sweep:
    """A sweep whose analysis answered with one number per configuration."""
    import pandas as pd

    results = [
        ReplayResult(
            assignment=dict(zip(factor_names, combo)),
            ranking=pd.DataFrame({"unit": ["(the answer)"], "score": [v]}),
            ok=True,
            value=float(v),
        )
        for combo, v in zip(design, values)
    ]
    return Sweep(
        factor_names=list(factor_names), design=[list(d) for d in design], results=results
    )


def test_a_choice_that_moves_a_quantity_is_measured_rather_than_reported_as_zero():
    """This is the whole reason the decomposition dispatches on the kind of answer.

    Every configuration of a quantity answer holds the same single unit, so building the matrix
    from set membership gives a column that never varies and every choice comes back at 0.000 --
    which reads as perfect robustness and is really the measurement not being taken.
    """
    choice = _choice("threshold", 0.5, [0.2, 0.8], kind=ChoiceKind.TECHNICAL)
    sweep = _number_sweep(["threshold"], [[0.2], [0.5], [0.8]], [40.0, 25.0, 10.0])

    run = verify(sweep=sweep, manifest=_manifest(choice), k=1, ranking=_ranking([25]))

    effect = {e.choice: e for e in run.sensitivity.effects}["threshold"]
    assert effect.total_effect > 0.9, "a choice that triples the answer must not read as inert"


def test_a_quantity_that_never_moves_is_still_reported_as_not_moving():
    """Check the checker: the dispatch must not manufacture an effect where there is none."""
    choice = _choice("threshold", 0.5, [0.2, 0.8], kind=ChoiceKind.TECHNICAL)
    sweep = _number_sweep(["threshold"], [[0.2], [0.5], [0.8]], [25.0, 25.0, 25.0])

    run = verify(sweep=sweep, manifest=_manifest(choice), k=1, ranking=_ranking([25]))

    effect = {e.choice: e for e in run.sensitivity.effects}["threshold"]
    assert effect.total_effect == 0.0


def test_a_ranking_sweep_is_unaffected_by_the_quantity_path():
    """The dispatch triggers only when every configuration reported a number."""
    choice = _choice("weighting", "equal", ["loss-first"], kind=ChoiceKind.TECHNICAL)
    sweep = _sweep(["weighting"], [["equal"], ["loss-first"]], [["a", "b"], ["a", "c"]])

    run = verify(sweep=sweep, manifest=_manifest(choice), k=2, ranking=_ranking([2, 1]))

    assert run.units_seen, "the set path must still populate the units it saw"
    assert {e.choice for e in run.sensitivity.effects} == {"weighting"}


# --------------------------------------------------------------------------------------
# Branches that only look like a decision
# --------------------------------------------------------------------------------------

from beacon.agent.verify import identical_branches  # noqa: E402


def test_a_choice_whose_branches_all_do_the_same_thing_is_reported():
    """The live case: three branches, identical, one commented "not implemented".

    The sweep ran all three levels, the decomposition reported no effect, and the run presented
    that as robustness.
    """
    code = (
        "import beacon_ws\n"
        "agg = beacon_ws.choice('zone_aggregation', 'max')\n"
        "if agg == 'max':\n    zone = zones.max()\n"
        "elif agg == 'mean':\n    zone = zones.max()  # not implemented\n"
        "else:\n    zone = zones.max()\n"
    )
    findings = identical_branches(code)

    assert len(findings) == 1
    assert findings[0].severity == "blocking"
    assert "zone_aggregation" in findings[0].message
    assert "3 of its 3 branches" in findings[0].message


def test_branches_that_genuinely_differ_are_left_alone():
    """Deciding whether two different computations mean the same thing is not a checker's job,
    and a false accusation sends someone rewriting correct code."""
    code = (
        "import beacon_ws\n"
        "agg = beacon_ws.choice('zone_aggregation', 'max')\n"
        "if agg == 'max':\n    zone = zones.max()\n"
        "elif agg == 'mean':\n    zone = zones.mean()\n"
        "else:\n    zone = zones.min()\n"
    )
    assert identical_branches(code) == []


def test_a_comment_does_not_make_two_branches_different():
    """Comments are absent from the tree, which is the point: the run behaves identically."""
    code = (
        "import beacon_ws\n"
        "cut = beacon_ws.choice('threshold', 0.5)\n"
        "if cut > 0.5:\n    keep = frame\n"
        "else:\n    keep = frame  # TODO: handle the low-threshold case\n"
    )
    assert len(identical_branches(code)) == 1


def test_reformatting_does_not_hide_a_duplicate():
    """Compared structurally, so spacing and line breaks cannot disguise the same computation."""
    code = (
        "import beacon_ws\n"
        "cut = beacon_ws.choice('threshold', 0.5)\n"
        "if cut > 0.5:\n    keep = frame[frame['a'] > 1]\n"
        "else:\n"
        "    keep = frame[\n        frame['a'] > 1\n    ]\n"
    )
    assert len(identical_branches(code)) == 1


def test_branches_on_something_other_than_a_recorded_choice_are_not_flagged():
    """Two identical branches on a value nobody records is ordinary code, not a dead decision."""
    code = "if county == 'Harris':\n    x = 1\nelse:\n    x = 1\n"
    assert identical_branches(code) == []


def test_only_some_branches_matching_is_still_reported():
    code = (
        "import beacon_ws\n"
        "agg = beacon_ws.choice('zone_aggregation', 'max')\n"
        "if agg == 'max':\n    zone = zones.max()\n"
        "elif agg == 'mean':\n    zone = zones.mean()\n"
        "else:\n    zone = zones.max()\n"
    )
    findings = identical_branches(code)

    assert len(findings) == 1
    assert "2 of its 3 branches" in findings[0].message


def test_code_that_does_not_parse_yields_nothing_rather_than_raising():
    """The parse failure is reported where the code was submitted; this must not double up."""
    assert identical_branches("if x ==\n") == []
    assert identical_branches(None) == []
    assert identical_branches("") == []


# -- a choice that reaches no computation --------------------------------------------------------


def test_a_choice_read_and_then_never_used_is_blocking():
    """The gap between the two checks either side of it. Reading the choice satisfies the one
    that asks whether the code read it; having no branches satisfies the one that asks whether
    the branches differ. A live run passed both with three such choices and reported every
    effect as exactly zero, which reads as an answer robust to its own assumptions."""
    from beacon.agent.verify import unread_after_binding

    code = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "cut = beacon_ws.choice('threshold', 0.5)\n"
        "metric = beacon_ws.choice('metric', 'eal')\n"
        "t['score'] = t['svi']\n"
        "beacon_ws.save_result(t, 'GEOID', 'score', 'x', 'tracts')\n"
    )

    findings = unread_after_binding(code)

    assert len(findings) == 2
    assert all(f.severity == "blocking" for f in findings)
    assert "was not wired up" in findings[0].message
    assert "threshold" in findings[0].message


def test_a_choice_the_analysis_actually_uses_is_left_alone():
    from beacon.agent.verify import unread_after_binding

    code = (
        "import beacon_ws\n"
        "t = beacon_ws.load('tracts')\n"
        "cut = beacon_ws.choice('threshold', 0.5)\n"
        "t = t[t.svi >= cut]\n"
        "beacon_ws.save_result(t, 'GEOID', 'svi', 'x', 'tracts')\n"
    )

    assert unread_after_binding(code) == []


def test_a_choice_used_only_to_report_itself_is_not_accused():
    """Whether a use is meaningful is not something a checker can decide, and a false accusation
    sends someone rewriting correct code."""
    from beacon.agent.verify import unread_after_binding

    code = (
        "import beacon_ws\n"
        "cut = beacon_ws.choice('threshold', 0.5)\n"
        "print(f'cut at {cut}')\n"
    )

    assert unread_after_binding(code) == []


def test_code_with_no_choices_and_code_that_does_not_parse_are_silent():
    from beacon.agent.verify import unread_after_binding

    assert unread_after_binding("import beacon_ws\nt = beacon_ws.load('tracts')\n") == []
    assert unread_after_binding("def (:") == []
    assert unread_after_binding(None) == []


def test_a_choice_pinned_by_the_screen_is_still_checked_for_being_bound():
    """Would fail by letting a pinned choice escape the never-bound check.

    Observed on two live runs: a person's answer the code never read moved nothing when varied
    alone, was pinned for that reason, and the review said nothing about it.
    """
    from beacon.agent.verify import inert_choices

    sweep = _sweep_with(["w", "s"], [[0.3, "x"], [0.7, "x"]], [["a", "b"], ["c", "d"]])
    sweep.screened_out = ["s"]
    manifest = Manifest(run_id="t", prompt="p")
    manifest.choices.append(Choice(stage="analyst", name="s", taken="x", alternatives=["y", "z"],
                                   kind=ChoiceKind.VALUE, settled_by=Settlement.HUMAN,
                                   rationale="a person chose"))
    code = "w = beacon_ws.choice('w', 0.3)"

    findings = inert_choices(sweep, manifest, code, k=2)

    assert [(f.severity, f.code) for f in findings] == [("blocking", "choice_never_bound:s")]
    assert "3 value(s), pinned by the screening pass" in findings[0].message


def test_a_bound_choice_pinned_by_the_screen_is_reported_as_inert():
    """Would fail by reporting a pinned choice nowhere but under a variable name."""
    from beacon.agent.verify import inert_choices

    sweep = _sweep_with(["w", "s"], [[0.3, "x"], [0.7, "x"]], [["a", "b"], ["c", "d"]])
    sweep.screened_out = ["s"]
    code = "w = beacon_ws.choice('w', 0.3)\ns = beacon_ws.choice('s', 'x')"

    findings = inert_choices(sweep, Manifest(run_id="t", prompt="p"), code, k=2)

    assert [(f.severity, f.code) for f in findings] == [("warning", "choice_inert:s")]
    assert "pinned by the screening pass" in findings[0].message


def test_the_sensitivity_record_says_whether_its_floor_was_measured():
    sweep = _sweep(["w"], [(1,), (2,)], [["a"], ["b"]])
    unmeasured = verify(sweep=sweep, manifest=_manifest(_choice("w", 1, [2])), k=1)
    measured = verify(sweep=sweep, manifest=_manifest(_choice("w", 1, [2])), k=1, noise_floor=0.2)

    assert unmeasured.sensitivity.noise_floor_measured is False
    assert measured.sensitivity.noise_floor_measured is True
    assert "no floor" in summarise(unmeasured)
    assert "no floor" not in summarise(measured)


# --------------------------------------------------------------------------------------
# A value question is dropped only when the choice moves nothing over the whole replayed set
# --------------------------------------------------------------------------------------

_FACTORIAL = [("i0", "j0"), ("i0", "j1"), ("i1", "j0"), ("i1", "j1")]


def _two_choices(i_kind=ChoiceKind.VALUE, j_kind=ChoiceKind.TECHNICAL):
    return _manifest(_choice("i", "i0", ["i1"], kind=i_kind), _choice("j", "j0", ["j1"], kind=j_kind))


def test_a_value_choice_that_matters_only_together_with_another_is_still_asked():
    """The referee's counterexample to dropping a question on the delivered configuration's slice.

    ``i`` changes the selected set only when ``j`` is at its other value, and the agent's ``j`` is
    ``j0``. The slice that holds ``j`` at ``j0`` shows ``i`` changing nothing, which used to settle
    it; across the four configurations ``i`` moves the set, so it is a question for a person.
    """
    sweep = _sweep(
        ["i", "j"], _FACTORIAL, [["a", "b"], ["a", "b"], ["a", "b"], ["a", "c"]]
    )
    sliced, _ = one_at_a_time_slice(sweep, "i", k=2)
    assert len({tuple(units) for units in sliced.values()}) == 1   # the slice cannot see it

    run = verify(sweep=sweep, manifest=_two_choices(), k=2, noise_floor=0.05)

    routed = {d.choice: d for d in run.decisions}
    effect = {e.choice: e for e in run.sensitivity.effects}["i"]
    assert effect.movement > 0
    assert routed["i"].route == "ask"
    assert "across the replayed configurations" in routed["i"].basis
    assert "still asked" in routed["i"].basis
    assert "i" in run.consequences   # the panel is still built, from the slice a person is shown


def test_a_value_choice_inert_in_every_pair_is_still_settled_when_others_move():
    """Check the checker: movement exactly zero over the whole set still drops the question,
    even though another choice in the same sweep moves the answer."""
    sweep = _sweep(
        ["i", "j"], _FACTORIAL, [["a", "b"], ["a", "c"], ["a", "b"], ["a", "c"]]
    )

    run = verify(sweep=sweep, manifest=_two_choices(), k=2, noise_floor=0.05)

    routed = {d.choice: d for d in run.decisions}
    assert {e.choice: e for e in run.sensitivity.effects}["i"].movement == 0
    assert routed["i"].route == "settle"
    assert "changes nothing" in routed["i"].basis
    assert "movement exactly 0" in routed["i"].basis
    assert "all 4 replayed configurations" in routed["i"].basis
    assert routed["j"].route == "span"
    assert "i" not in run.consequences


def test_a_value_choice_that_moves_a_quantity_is_asked_not_settled_by_a_constant_unit_set():
    """A quantity's priority set is always the one unit "(the answer)", so the slice always looked
    identical and a value choice that tripled the number was settled as changing nothing."""
    choice = _choice("threshold", 0.5, [0.2, 0.8], kind=ChoiceKind.VALUE)
    sweep = _number_sweep(["threshold"], [[0.5], [0.2], [0.8]], [25.0, 40.0, 10.0])

    run = verify(sweep=sweep, manifest=_manifest(choice), k=1, ranking=_ranking([25]))

    assert {d.choice: d for d in run.decisions}["threshold"].route == "ask"


# --------------------------------------------------------------------------------------
# A decomposition over a design with failed configurations is not converged
# --------------------------------------------------------------------------------------


def test_a_failed_configuration_leaves_the_decomposition_unconverged_and_flagged():
    sweep = _sweep(
        ["a", "b"], [("a0", "b0"), ("a0", "b1"), ("a1", "b0"), ("a1", "b1")],
        [["u1"], ["u2"], ["u3"], []], ok=[True, True, True, False],
    )
    manifest = _manifest(_choice("a", "a0", ["a1"]), _choice("b", "b0", ["b1"]))

    run = verify(sweep=sweep, manifest=manifest, k=1, noise_floor=0.1)

    assert run.sensitivity.converged is False
    assert run.sensitivity.complete_design is False
    assert run.sensitivity.incomplete_design is True
    assert "3 of 4 configurations present" in run.sensitivity.design_gap
    assert any("not marked converged" in n for n in manifest.notes)
    assert "NOT marked converged" in summarise(run)


def test_losing_every_configuration_of_one_level_is_also_an_incomplete_design():
    """The cells that ran are a complete product of the levels that remain, so the product check
    sees nothing missing; but a level was lost, and the product enumerated was not the one run."""
    sweep = _sweep(
        ["a"], [("a0",), ("a1",), ("a2",)], [["u1"], ["u2"], []], ok=[True, True, False]
    )

    run = verify(sweep=sweep, manifest=_manifest(_choice("a", "a0", ["a1", "a2"])), k=1,
                 noise_floor=0.1)

    assert run.sensitivity.converged is False and run.sensitivity.incomplete_design
    assert "a = 'a2'" in run.sensitivity.design_gap


def test_a_complete_design_is_still_converged():
    sweep = _sweep(["a"], [("a0",), ("a1",)], [["u1"], ["u2"]])

    run = verify(sweep=sweep, manifest=_manifest(_choice("a", "a0", ["a1"])), k=1,
                 noise_floor=0.1)

    assert run.sensitivity.converged is True
    assert run.sensitivity.incomplete_design is False
    assert run.sensitivity.design_gap == ""


def test_an_incomplete_design_is_a_warning_in_the_findings_not_a_block():
    """Not converged for want of configurations is not a reason to block the run, and the
    sample-size remedy the convergence check gives does not apply to an enumerated product."""
    sweep = _sweep(
        ["a"], [("a0",), ("a1",), ("a2",)], [["u1"], ["u2"], []], ok=[True, True, False]
    )

    run = verify(sweep=sweep, manifest=_manifest(_choice("a", "a0", ["a1", "a2"])), k=1,
                 noise_floor=0.1)

    assert not [f for f in run.findings if f.code == "not_converged"]
    quality = [f for f in run.findings if "decomposition_quality" in str(f.code)]
    assert quality and all(f.severity == "warning" for f in quality)


# --------------------------------------------------------------------------------------
# With no measured floor a technical choice settles only if it moved nothing at all
# --------------------------------------------------------------------------------------


def test_with_no_floor_a_technical_choice_that_moved_the_set_is_asked():
    sweep = _sweep(["w"], [(1,), (2,)], [["a", "b"], ["a", "c"]])
    manifest = _manifest(_choice("w", 1, [2], kind=ChoiceKind.TECHNICAL))

    run = verify(sweep=sweep, manifest=manifest, k=2)

    routed = run.decisions[0]
    assert run.floor_measured is False
    assert routed.route == "ask"
    assert "no floor measured" in routed.basis


def test_with_no_floor_a_technical_choice_that_moved_nothing_settles_as_inert():
    sweep = _sweep(["w"], [(1,), (2,)], [["a", "b"], ["a", "b"]])
    manifest = _manifest(_choice("w", 1, [2], kind=ChoiceKind.TECHNICAL))

    run = verify(sweep=sweep, manifest=manifest, k=2)

    routed = run.decisions[0]
    assert routed.route == "settle"
    assert "inert on this data, no floor measured" in routed.basis


def test_with_a_measured_floor_a_technical_choice_that_moved_the_set_is_still_spanned():
    sweep = _sweep(["w"], [(1,), (2,)], [["a", "b"], ["a", "c"]])
    manifest = _manifest(_choice("w", 1, [2], kind=ChoiceKind.TECHNICAL))

    run = verify(sweep=sweep, manifest=manifest, k=2, noise_floor=0.05)

    assert run.decisions[0].route == "span"


# --------------------------------------------------------------------------------------
# Replay equality (B2): the replay at the taken values must reproduce the delivered answer
# --------------------------------------------------------------------------------------


def _delivered(units, scores=None):
    import pandas as pd

    return pd.DataFrame({"unit": list(units),
                         "score": list(scores) if scores is not None
                         else list(range(len(units), 0, -1))})


def _equality_sweep():
    # taken configuration first (w = 1), as the replay builds it
    return _sweep_with(["w"], [[1], [2]], [["a", "b"], ["a", "c"]])


def _equality_manifest():
    return _manifest(_choice("w", 1, [2], kind=ChoiceKind.TECHNICAL))


def test_a_replay_that_reproduces_the_delivered_set_passes_and_is_recorded():
    manifest = _equality_manifest()

    run = verify(sweep=_equality_sweep(), manifest=manifest, k=2, noise_floor=0.1,
                 delivered_ranking=_delivered(["b", "a", "c"]))   # same set, other order

    assert run.replay_equality.verdict == "pass"
    assert manifest.replay_equality["verdict"] == "pass"
    assert not any("replay equality" in n for n in manifest.notes)


def test_a_replay_that_differs_from_the_delivered_set_fails_loudly_with_the_mismatch():
    manifest = _equality_manifest()

    run = verify(sweep=_equality_sweep(), manifest=manifest, k=2, noise_floor=0.1,
                 delivered_ranking=_delivered(["a", "z", "b"]))

    equality = run.replay_equality
    assert equality.verdict == "fail"
    assert equality.only_delivered == ["z"] and equality.only_replayed == ["b"]
    assert manifest.replay_equality["only_delivered"] == ["z"]
    assert any(n.startswith("replay equality: FAILED") for n in manifest.notes)
    assert "REPLAY EQUALITY FAILED" in summarise(run)
    failed = [f for f in run.findings if f.code == "compute.replay_equality"]
    assert failed and failed[0].severity == "blocking"


def test_units_tied_at_the_cut_taken_in_another_order_are_the_same_answer():
    """Handled as the override check handles them: the rankings are the same apart from the
    order of units with equal scores, so the two sets are not a mismatch."""
    import pandas as pd

    replayed = ReplayResult(
        assignment={"w": 1}, ok=True,
        ranking=pd.DataFrame({"unit": ["a", "c", "b"], "score": [3.0, 2.0, 2.0]}),
    )
    sweep = Sweep(factor_names=["w"], design=[[1]], results=[replayed])

    run = verify(sweep=sweep, manifest=_equality_manifest(), k=2, noise_floor=0.1,
                 delivered_ranking=_delivered(["a", "b", "c"], [3.0, 2.0, 2.0 + 1e-12]))

    assert run.replay_equality.verdict == "pass"
    assert run.replay_equality.tie_order_only is True


def test_a_replay_that_failed_at_the_taken_values_fails_the_check():
    sweep = _sweep_with(["w"], [[1], [2]], [["a", "b"], ["a", "c"]])
    sweep.results[0] = ReplayResult(assignment={"w": 1}, ranking=None, ok=False,
                                    stderr="KeyError: 'svi'")

    run = verify(sweep=sweep, manifest=_equality_manifest(), k=2, noise_floor=0.1,
                 delivered_ranking=_delivered(["a", "b"]))

    assert run.replay_equality.verdict == "fail"
    assert "KeyError" in run.replay_equality.reason


def test_a_quantity_is_compared_by_its_value_not_by_its_one_unit():
    sweep = _number_sweep(["w"], [[1], [2]], [25.0, 40.0])
    manifest = _manifest(_choice("w", 1, [2], kind=ChoiceKind.TECHNICAL))

    same = verify(sweep=sweep, manifest=manifest, k=1, delivered_ranking=_delivered(
        ["(the answer)"], [25.0]))
    other = verify(sweep=sweep, manifest=_manifest(_choice("w", 1, [2])), k=1,
                   delivered_ranking=_delivered(["(the answer)"], [26.0]))

    assert same.replay_equality.verdict == "pass"
    assert other.replay_equality.verdict == "fail"


def test_without_a_delivered_ranking_the_check_says_it_was_not_made():
    manifest = _equality_manifest()

    run = verify(sweep=_equality_sweep(), manifest=manifest, k=2, noise_floor=0.1)

    assert run.replay_equality.verdict == "not checked"
    assert manifest.replay_equality is None
