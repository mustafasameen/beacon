"""Tests for beacon.hitl: putting GATE's ``ask`` decisions to a person.

GATE decides what to ask; this package is what asks it. Every test here runs without a
TTY and without a network, the same as the suite as a whole. Choice, Decision and
Sensitivity objects are built by hand throughout; nothing here touches a real pipeline run.
"""

from __future__ import annotations

import io

import pytest
from rich.console import Console

from beacon.analysis.tradeoff import weight_sweep
from beacon.hitl import (
    MAX_LISTED_UNITS,
    Consequence,
    HitlAnswerError,
    HitlError,
    build_question,
    consequence_always_in_count,
    consequence_from_weight_sweep,
    consequence_impacts,
    describe_consequence_change,
    describe_cost,
    print_question,
    run_hitl,
    run_hitl_on_priority_set,
)
from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement
from beacon.contracts import Analysis, Decision, Frame, PrioritySet, Request, Sensitivity


def _choice(
    kind: ChoiceKind,
    *,
    name: str = "choice",
    taken: str = "recommended",
    alternatives: list[str] | None = None,
    total_effect: float | None = None,
    stage: str = "frame",
    rationale: str = "test rationale",
) -> Choice:
    """Build a minimal, valid Choice of the given kind, mirroring test_gate.py's helper."""
    return Choice(
        stage=stage,
        name=name,
        taken=taken,
        alternatives=["alternative"] if alternatives is None else alternatives,
        kind=kind,
        settled_by=Settlement.DEFAULT,
        rationale=rationale,
        total_effect=total_effect,
    )


def _ask(choice: Choice, basis: str = "test basis") -> Decision:
    return Decision(choice=choice.name, route="ask", basis=basis)


def _console(width: int = 120) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(file=buf, width=width, highlight=False), buf


def _manifest_with(*choices: Choice) -> Manifest:
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    for choice in choices:
        manifest.record_choice(choice)
    return manifest


# ---------------------------------------------------------------------------------------
# presenting a question
# ---------------------------------------------------------------------------------------


def test_question_renders_alternatives_recommendation_and_basis():
    """A rendered question must show every recorded option, mark which one the agent
    would take, and state why the person is being asked at all."""
    choice = _choice(
        ChoiceKind.VALUE,
        name="priority_weighting",
        taken="life_safety_first",
        alternatives=["long_term_recovery_first"],
    )
    decision = _ask(choice, basis="value-laden: no measurement settles it")
    question = build_question(decision, choice, sensitivity=None)
    console, buf = _console()

    print_question(question, 1, 1, console)
    text = " ".join(buf.getvalue().split())

    assert "life_safety_first" in text
    assert "long_term_recovery_first" in text
    assert "agent recommends this" in text
    assert "value-laden: no measurement settles it" in text


def test_value_and_technical_questions_get_distinct_kind_labels():
    """A person answering must be able to tell a judgement call from a contested
    technical question; the two must not collapse into the same label."""
    value_choice = _choice(ChoiceKind.VALUE, name="weighting")
    technical_choice = _choice(ChoiceKind.TECHNICAL, name="join_predicate", total_effect=None)

    value_question = build_question(_ask(value_choice), value_choice, sensitivity=None)
    technical_question = build_question(_ask(technical_choice), technical_choice, sensitivity=None)

    assert value_question.kind_label == "value-laden"
    assert technical_question.kind_label == "technical"
    assert value_question.kind_explanation != technical_question.kind_explanation


def test_options_always_start_with_the_recommendation_even_if_duplicated():
    """The numbered list a person answers against must put the agent's proposal first,
    even if an upstream stage happened to also list it among the alternatives."""
    choice = _choice(ChoiceKind.TECHNICAL, taken="x", alternatives=["x", "y"], total_effect=None)
    question = build_question(_ask(choice), choice, sensitivity=None)

    assert question.options == ["x", "y"]
    assert question.recommended == "x"


def test_cost_text_reports_an_unmeasured_effect_plainly_rather_than_omitting_it():
    """A choice whose effect was never measured must say so, not be silently blank --
    absence of a measurement is not the same thing as a small effect."""
    choice = _choice(ChoiceKind.TECHNICAL, total_effect=None)
    text = describe_cost(choice, sensitivity=None)
    assert "not measured" in text


def test_cost_text_states_the_effect_against_the_measured_noise_floor():
    """When the effect was measured and a noise floor is available, both numbers must
    appear so a person can judge the cost against the run's own uncertainty."""
    choice = _choice(ChoiceKind.VALUE, total_effect=0.42)
    sensitivity = Sensitivity(noise_floor=0.598, effects=[], converged=True)
    text = describe_cost(choice, sensitivity)
    assert "0.420" in text
    assert "0.598" in text


# ---------------------------------------------------------------------------------------
# showing what an answer would change
# ---------------------------------------------------------------------------------------


def test_question_without_consequence_renders_unchanged():
    """A question built without a Consequence must not grow a 'What changes' block --
    most callers will not have one, and this feature must not alter their output."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    question = build_question(_ask(choice), choice, sensitivity=None)
    assert question.consequence is None
    assert consequence_impacts(question) is None
    assert consequence_always_in_count(question) is None
    console, buf = _console()

    print_question(question, 1, 1, console)

    assert "What changes" not in buf.getvalue()


def test_consequence_block_shows_entering_and_leaving_units():
    """With a priority set per alternative, the panel must name which units enter and
    which leave relative to the recommendation, not just that the choice is contested."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    consequence = Consequence(
        per_alternative={
            "a": ["t1", "t2", "t3", "t4"],
            "b": ["t1", "t2", "t5", "t6"],
        }
    )
    question = build_question(_ask(choice), choice, sensitivity=None, consequence=consequence)

    assert consequence_always_in_count(question) == 2  # t1, t2 survive either way
    impacts = consequence_impacts(question)
    assert len(impacts) == 1
    impact = impacts[0]
    assert impact.alternative == "b"
    assert impact.entering == ["t5", "t6"]
    assert impact.leaving == ["t3", "t4"]
    assert impact.entering_omitted == 0
    assert impact.leaving_omitted == 0

    console, buf = _console()
    print_question(question, 1, 1, console)
    text = " ".join(buf.getvalue().split())

    assert "2 unit(s) are in the priority set under every alternative" in text
    assert "t5" in text and "t6" in text
    assert "t3" in text and "t4" in text


def test_identical_priority_sets_report_no_change():
    """When an alternative produces the exact same priority set as the recommendation,
    the panel must say so plainly rather than showing an empty change with no comment."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    same_units = ["t1", "t2", "t3"]
    consequence = Consequence(per_alternative={"a": same_units, "b": list(same_units)})
    question = build_question(_ask(choice), choice, sensitivity=None, consequence=consequence)

    impact = consequence_impacts(question)[0]
    assert impact.changed is False
    assert describe_consequence_change(impact) == (
        "This alternative would not change the priority set at all."
    )

    console, buf = _console()
    print_question(question, 1, 1, console)
    assert "would not change the priority set at all" in buf.getvalue()


def test_consequence_list_is_capped_with_a_remainder_count():
    """A long list of changed units must be capped for readability, but the cap must
    never hide how many were left out -- that count is printed, not dropped."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    rec_units = [f"leaving{i}" for i in range(20)]
    alt_units = [f"entering{i}" for i in range(15)]  # entirely disjoint from rec_units
    consequence = Consequence(per_alternative={"a": rec_units, "b": alt_units})
    question = build_question(_ask(choice), choice, sensitivity=None, consequence=consequence)

    impact = consequence_impacts(question)[0]
    assert impact.entering_total == 15
    assert len(impact.entering) == MAX_LISTED_UNITS
    assert impact.entering_omitted == 15 - MAX_LISTED_UNITS
    assert impact.leaving_total == 20
    assert len(impact.leaving) == MAX_LISTED_UNITS
    assert impact.leaving_omitted == 20 - MAX_LISTED_UNITS

    console, buf = _console()
    print_question(question, 1, 1, console)
    text = " ".join(buf.getvalue().split())

    assert f"and {impact.entering_omitted} more" in text
    assert f"and {impact.leaving_omitted} more" in text


def test_consequence_must_cover_every_option_or_build_question_raises():
    """A Consequence missing the priority set for a listed option leaves the comparison
    against the recommendation undefined; that must raise rather than render half a panel."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    consequence = Consequence(per_alternative={"a": ["t1"]})  # "b" is missing

    with pytest.raises(ValueError):
        build_question(_ask(choice), choice, sensitivity=None, consequence=consequence)


def test_consequence_from_weight_sweep_reshapes_the_trace_without_recomputing():
    """The sweep-to-consequence helper must reuse each SweepPoint's own selected set, not
    derive a new one -- the HITL layer is a presenter, not a second place that ranks."""
    candidates = {
        "t1": {"risk": 10.0, "recovery": 1.0},
        "t2": {"risk": 1.0, "recovery": 10.0},
        "t3": {"risk": 5.0, "recovery": 5.0},
    }
    objectives = {"risk": "max", "recovery": "max"}
    sweep = weight_sweep(candidates, objectives, budget_k=1, steps=3)  # weights 0, 0.5, 1

    consequence = consequence_from_weight_sweep(sweep)

    assert set(consequence.per_alternative) == {point.weight for point in sweep}
    for point in sweep:
        assert consequence.per_alternative[point.weight] == point.selected


# ---------------------------------------------------------------------------------------
# recording the answer
# ---------------------------------------------------------------------------------------


def test_supplied_answer_sets_taken_and_settlement_human():
    """A person's answer, however it arrives, must update the Choice's taken value and
    mark it as settled by a human."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    manifest = _manifest_with(choice)
    console, _ = _console()

    run_hitl(manifest, [_ask(choice)], answers={"weighting": "b"}, console=console)

    assert choice.taken == "b"
    assert choice.settled_by is Settlement.HUMAN


def test_accepting_the_recommendation_still_records_human_not_default():
    """A person choosing exactly what the agent already proposed is still a person
    deciding. Recording it as DEFAULT would erase the difference between someone
    agreeing and nobody being asked."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    manifest = _manifest_with(choice)
    console, _ = _console()

    summary = run_hitl(manifest, [_ask(choice)], answers={"weighting": "a"}, console=console)

    assert choice.settled_by is Settlement.HUMAN
    assert summary.records[0].matched is True
    assert summary.records[0].settlement is Settlement.HUMAN


def test_the_agents_proposal_survives_so_agreement_can_be_computed():
    """Overwriting taken with a person's corrected answer must not lose the agent's
    original proposal -- otherwise the agent's own accuracy can never be measured."""
    choice = _choice(ChoiceKind.TECHNICAL, name="join_predicate", taken="nearest_centroid",
                      alternatives=["areal_interpolation"], total_effect=None)
    manifest = _manifest_with(choice)
    console, _ = _console()

    summary = run_hitl(
        manifest, [_ask(choice)], answers={"join_predicate": "areal_interpolation"},
        console=console,
    )

    record = summary.records[0]
    assert record.recommended == "nearest_centroid"
    assert record.selected == "areal_interpolation"
    assert record.matched is False
    # the proposal must also be recoverable from the manifest itself, not only in memory
    assert any("nearest_centroid" in note and "areal_interpolation" in note
               for note in manifest.notes)


def test_defaults_flag_records_default_and_notes_non_interactivity():
    """--defaults must accept the agent's own recommendation, mark it DEFAULT rather
    than HUMAN since nobody was asked, and say on the manifest that it happened."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="life_safety_first",
                      alternatives=["long_term_recovery_first"])
    manifest = _manifest_with(choice)
    console, _ = _console()

    summary = run_hitl(manifest, [_ask(choice)], defaults=True, console=console)

    assert choice.taken == "life_safety_first"
    assert choice.settled_by is Settlement.DEFAULT
    assert summary.records[0].settlement is Settlement.DEFAULT
    assert any("non-interactive" in note for note in manifest.notes)


def test_agreement_rate_excludes_choices_nobody_was_asked_about():
    """A defaulted choice always 'matches' its own recommendation trivially. Folding it
    into the agreement rate would let unattended defaults inflate a number that is
    supposed to mean how often a person who actually looked agreed with the agent."""
    asked = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    defaulted = _choice(ChoiceKind.TECHNICAL, name="join_predicate", taken="x",
                         alternatives=["y"], total_effect=None)
    manifest = _manifest_with(asked, defaulted)
    console, _ = _console()

    summary = run_hitl(
        manifest,
        [_ask(asked), _ask(defaulted)],
        answers={"weighting": "a"},  # agrees with the recommendation
        defaults=True,  # covers the second, unanswered choice
        console=console,
    )

    assert len(summary.defaulted) == 1
    assert len(summary.answered_by_human) == 1
    assert summary.agreement_count == 1
    assert summary.agreement_rate == 1.0  # not 1.0 diluted by, nor inflated with, the default


# ---------------------------------------------------------------------------------------
# non-interactive operation
# ---------------------------------------------------------------------------------------


def test_missing_tty_falls_back_to_defaults_without_blocking_on_a_read():
    """A stream that is not a TTY must fall back to the agent's proposal immediately,
    never attempting a read that would never return in an unattended run."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    manifest = _manifest_with(choice)
    console, _ = _console()
    stream = io.StringIO("1\n")  # content that would change the outcome if it were read

    summary = run_hitl(manifest, [_ask(choice)], console=console, input_stream=stream)

    assert summary.interactive is False
    assert choice.settled_by is Settlement.DEFAULT
    assert choice.taken == "a"
    assert stream.tell() == 0  # never read from


def test_invalid_interactive_answer_reprompts_rather_than_crashing_or_defaulting():
    """An out-of-range or unparseable entry at a live prompt must be rejected and asked
    again, not crash the session and not silently fall back to a default."""
    choice = _choice(ChoiceKind.TECHNICAL, name="join_predicate", taken="a",
                      alternatives=["b"], total_effect=None)
    manifest = _manifest_with(choice)
    console, buf = _console()
    # "bogus" is not a number; "99" is out of range for a 2-option question; "2" is valid
    stream = io.StringIO("bogus\n99\n2\n")

    summary = run_hitl(
        manifest, [_ask(choice)], console=console, input_stream=stream, interactive=True,
    )

    transcript = buf.getvalue()
    assert "is not a number" in transcript
    assert "out of range" in transcript
    assert choice.taken == "b"  # the eventual valid answer, not the recommendation
    assert summary.records[0].settlement is Settlement.HUMAN  # answered, not defaulted


def test_supplied_answer_may_be_a_one_based_index_into_the_options():
    """A scripted caller that knows position rather than the exact recorded value must
    still be able to answer, since option values are not always convenient literals."""
    choice = _choice(ChoiceKind.TECHNICAL, name="join_predicate", taken="nearest_centroid",
                      alternatives=["areal_interpolation", "zonal_mean"], total_effect=None)
    manifest = _manifest_with(choice)
    console, _ = _console()

    run_hitl(manifest, [_ask(choice)], answers={"join_predicate": 3}, console=console)

    assert choice.taken == "zonal_mean"


def test_unresolvable_supplied_answer_raises_a_clear_error():
    """A programmatically supplied answer that matches nothing is a caller error and
    must raise a named exception, not be guessed at or silently ignored."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    manifest = _manifest_with(choice)
    console, _ = _console()

    with pytest.raises(HitlAnswerError):
        run_hitl(manifest, [_ask(choice)], answers={"weighting": "not an option"}, console=console)


# ---------------------------------------------------------------------------------------
# routing and data integrity
# ---------------------------------------------------------------------------------------


def test_settle_and_span_decisions_are_ignored():
    """Only decisions GATE routed to ask are this module's business; settle and span
    decisions must pass through untouched and unrecorded."""
    choice = _choice(ChoiceKind.RULE, name="geojson_crs", taken="epsg4326", alternatives=["x"])
    manifest = _manifest_with(choice)
    console, _ = _console()

    settle_decision = Decision(choice="geojson_crs", route="settle", basis="a rule settles it")
    summary = run_hitl(manifest, [settle_decision], console=console)

    assert summary.records == []
    assert choice.settled_by is Settlement.DEFAULT  # untouched
    assert manifest.notes == []


def test_ask_decision_with_no_matching_choice_raises():
    """A Decision naming a choice absent from the manifest is a data-integrity failure,
    not a question with no answer; it must raise rather than being skipped quietly."""
    manifest = Manifest(prompt="rank census tracts by flood exposure")
    console, _ = _console()
    orphan_decision = Decision(choice="nonexistent", route="ask", basis="basis")

    with pytest.raises(HitlError):
        run_hitl(manifest, [orphan_decision], console=console)


# ---------------------------------------------------------------------------------------
# the PrioritySet convenience wrapper
# ---------------------------------------------------------------------------------------


def _priority_set(manifest: Manifest | None, decisions: list[Decision],
                   sensitivity: Sensitivity | None) -> PrioritySet:
    return PrioritySet(
        request=Request(prompt="rank census tracts by flood exposure"),
        frame=Frame(objective="prioritize", hazard="flood", region="harris_county_tx"),
        analysis=Analysis(),
        sensitivity=sensitivity,
        decisions=decisions,
        manifest=manifest,
    )


def test_run_hitl_on_priority_set_pulls_manifest_decisions_and_sensitivity():
    """The convenience wrapper must behave exactly like calling run_hitl directly with
    the PrioritySet's own manifest, decisions and sensitivity."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    manifest = _manifest_with(choice)
    sensitivity = Sensitivity(noise_floor=0.1, effects=[], converged=True)
    priority_set = _priority_set(manifest, [_ask(choice)], sensitivity)
    console, _ = _console()

    summary = run_hitl_on_priority_set(
        priority_set, answers={"weighting": "b"}, console=console,
    )

    assert choice.taken == "b" and choice.settled_by is Settlement.HUMAN
    assert summary.records[0].choice == "weighting"


def test_run_hitl_on_priority_set_without_a_manifest_raises():
    """A PrioritySet built without a manifest has nowhere to record an answer; the
    wrapper must refuse rather than crash on attribute access deeper in the call."""
    priority_set = _priority_set(None, [], None)
    with pytest.raises(HitlError):
        run_hitl_on_priority_set(priority_set)


def test_a_value_choice_shows_its_cost_from_the_sensitivity(tmp_path):
    """The gate attaches an effect only to TECHNICAL choices, so VALUE ones need the fallback.

    Without it the questions that carry the most weight are the only ones whose cost line reads
    "not measured", while the same panel's own basis line quotes the measured number. A planner
    seeing both is right to distrust the panel.
    """
    from beacon.hitl.model import describe_cost
    from beacon.contracts import Effect, Sensitivity

    choice = Choice(
        stage="analyst",
        name="loss_weight",
        taken=0.5,
        alternatives=[0.3, 0.7],
        kind=ChoiceKind.VALUE,
        settled_by=Settlement.DEFAULT,
        rationale="value-laden",
    )
    assert choice.total_effect is None
    # The numbers are a real run's, with one correction: the cost line quotes ``movement``,
    # the distance the floor is also measured in, not the Sobol share. The share was what this
    # test asserted on before, and a share compared against a distance is not a comparison.
    sensitivity = Sensitivity(
        noise_floor=0.5977,
        effects=[
            Effect(
                choice="loss_weight", first_order=0.1949, total_effect=0.4365, movement=0.4365
            )
        ],
        converged=True,
    )

    text = describe_cost(choice, sensitivity)
    assert "not measured" not in text
    assert "0.436" in text
    # The fact a planner most needs: this choice moves the answer less than the data's own
    # margins do, so arguing between 0.3 and 0.7 is arguing below the noise.
    assert "at or below this run's noise floor" in text


def test_run_hitl_passes_consequences_through_to_the_question(tmp_path):
    """The consequence machinery exists; this is the wire that reaches the person using it."""
    from beacon.hitl import Consequence, run_hitl
    from beacon.contracts import Decision

    manifest = Manifest(run_id="t", prompt="t")
    choice = Choice(
        stage="analyst",
        name="w",
        taken=0.5,
        alternatives=[0.3],
        kind=ChoiceKind.VALUE,
        settled_by=Settlement.DEFAULT,
        rationale="value-laden",
    )
    manifest.record_choice(choice)
    decision = Decision(choice="w", route="ask", basis="value-laden")
    consequence = Consequence(per_alternative={0.5: ["a", "b"], 0.3: ["a", "c"]})

    console = Console(width=100, record=True)
    run_hitl(
        manifest,
        [decision],
        consequences={"w": consequence},
        answers={"w": 1},
        console=console,
    )
    text = console.export_text()
    assert "What changes" in text
    assert "enters (1): c" in text


def test_commit_first_withholds_which_option_the_agent_would_pick(tmp_path):
    """An agreement rate collected from an anchored panel measures compliance, not agreement.

    Echterhoff et al. (CHI 2022) measure the anchoring effect of an AI suggestion in sequential
    decision tasks. The machine-side analogue is stronger still: a judge shown a candidate
    scores plausibility, and only one that commits its own answer first discriminates
    (0.719 against 0.012, Zhou arXiv:2607.05904). This is the same fix applied to a person.
    """
    from beacon.hitl.model import build_question
    from beacon.hitl.present import render_question
    from beacon.contracts import Decision

    choice = Choice(
        stage="analyst",
        name="w",
        taken=0.5,
        alternatives=[0.3],
        kind=ChoiceKind.VALUE,
        settled_by=Settlement.DEFAULT,
        rationale="value-laden",
    )
    question = build_question(Decision(choice="w", route="ask", basis="value-laden"), choice, None)

    shown = Console(width=90, record=True)
    shown.print(render_question(question, 1, 1, reveal_recommendation=True))
    assert "the agent recommends this" in shown.export_text()

    hidden = Console(width=90, record=True)
    hidden.print(render_question(question, 1, 1, reveal_recommendation=False))
    text = hidden.export_text()
    assert "the agent recommends this" not in text
    # Both options are still offered, in the same order: only the endorsement is withheld.
    assert "0.5" in text and "0.3" in text


def test_the_panel_asks_the_agents_question_not_the_variable_name(tmp_path):
    """A planner reads the question. 'loss_weight' is nobody's idea of one."""
    from beacon.hitl.model import build_question
    from beacon.hitl.present import render_question
    from beacon.contracts import Decision

    choice = Choice(
        stage="analyst",
        name="loss_weight",
        taken=0.5,
        alternatives=[0.3],
        kind=ChoiceKind.VALUE,
        settled_by=Settlement.DEFAULT,
        rationale="the request said balance without saying how",
        question="How much should economic loss count against social vulnerability?",
    )
    question = build_question(
        Decision(choice="loss_weight", route="ask", basis="value-laden"), choice, None
    )
    console = Console(width=96, record=True)
    console.print(render_question(question, 1, 1))
    text = console.export_text()

    assert "How much should economic loss count against social vulnerability?" in text
    assert 'Which alternative should settle "loss_weight"' not in text


def test_a_choice_with_no_question_still_renders(tmp_path):
    """Older records, and technical choices, carry no question and must not break."""
    from beacon.hitl.model import build_question
    from beacon.hitl.present import render_question
    from beacon.contracts import Decision

    choice = Choice(
        stage="analyst",
        name="zonal_statistic",
        taken="min",
        alternatives=["mean"],
        kind=ChoiceKind.TECHNICAL,
        settled_by=Settlement.DEFAULT,
        rationale="lowest point is what floods first",
    )
    question = build_question(
        Decision(choice="zonal_statistic", route="ask", basis="unmeasured"), choice, None
    )
    console = Console(width=96, record=True)
    console.print(render_question(question, 1, 1))

    assert "zonal_statistic" in console.export_text()


def test_run_hitl_actually_withholds_the_recommendation_under_commit_first(tmp_path):
    """The wiring, not the unit: commit_first must reach the rendered panel.

    ``test_commit_first_withholds_which_option_the_agent_would_pick`` calls ``render_question``
    directly, so it passed for as long as the flag was disconnected -- ``print_question`` did
    not forward ``reveal_recommendation`` and ``session.py`` computed ``reveal`` without using
    it, which meant ``commit_first`` changed nothing a person saw. A test that exercises a unit
    the caller bypasses confirms a capability the system does not have.
    """
    manifest = Manifest(run_id="t", prompt="which facilities are most exposed")
    manifest.record_choice(
        Choice(
            stage="analyst",
            name="w",
            taken=0.5,
            alternatives=[0.3],
            kind=ChoiceKind.VALUE,
            settled_by=Settlement.DEFAULT,
            rationale="value-laden",
            question="How should the two be weighed?",
        )
    )
    decisions = [Decision(choice="w", route="ask", basis="value-laden")]

    console = Console(width=90, record=True)
    run_hitl(
        manifest,
        decisions,
        answers={"w": 0.3},
        commit_first=True,
        console=console,
        announce_summary=False,
    )
    text = console.export_text()

    assert "the agent recommends this" not in text
    # ...and once the answer is committed, the person is told what it would have picked.
    assert "the agent would have picked" in text
    assert "differs from your answer" in text


def test_run_hitl_shows_the_recommendation_when_not_committing_first():
    """The default path is unchanged: the panel carries the agent's pick and adds no epilogue."""
    manifest = Manifest(run_id="t", prompt="which facilities are most exposed")
    manifest.record_choice(
        Choice(
            stage="analyst",
            name="w",
            taken=0.5,
            alternatives=[0.3],
            kind=ChoiceKind.VALUE,
            settled_by=Settlement.DEFAULT,
            rationale="value-laden",
            question="How should the two be weighed?",
        )
    )

    console = Console(width=90, record=True)
    run_hitl(
        manifest,
        [Decision(choice="w", route="ask", basis="value-laden")],
        answers={"w": 0.3},
        console=console,
        announce_summary=False,
    )
    text = console.export_text()

    assert "the agent recommends this" in text
    assert "the agent would have picked" not in text


def test_one_question_sent_as_a_bare_string_is_one_question(tmp_path):
    """A string is iterable, so listing its characters produced a declaration of 128 open
    judgements from a single sentence, and the count reached the report as though it were real."""
    from beacon.agent.preflight import Preflight, make_declare_tool
    from beacon.manifest import Manifest

    manifest = Manifest(run_id="t", prompt="t")
    preflight = Preflight()
    tool = make_declare_tool(preflight, manifest)

    tool.handler({"has_open_questions": True, "questions": "Whether tracts with no residents count"})

    assert preflight.open_questions == ["Whether tracts with no residents count"]
    assert "1 open judgement(s)" in " ".join(manifest.notes)


def test_a_list_of_questions_is_still_a_list(tmp_path):
    from beacon.agent.preflight import Preflight, make_declare_tool
    from beacon.manifest import Manifest

    manifest = Manifest(run_id="t", prompt="t")
    preflight = Preflight()
    make_declare_tool(preflight, manifest).handler(
        {"has_open_questions": True, "questions": ["first one", "second one"]}
    )

    assert preflight.open_questions == ["first one", "second one"]


# ---------------------------------------------------------------------------------------
# answering through a callable: a scripted run with a person behind it
# ---------------------------------------------------------------------------------------


def test_an_answerer_settles_the_choice_as_a_human_decision():
    """A run with no terminal can still put its questions to a person. What comes back is
    matched the way a typed answer is, and recorded as the person's decision."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    manifest = _manifest_with(choice)
    console, _ = _console()
    seen: list[dict] = []

    def answerer(payload):
        seen.append(payload)
        return "2"  # the number beside the option, as a person would type it

    summary = run_hitl(manifest, [_ask(choice)], answerer=answerer, console=console)

    assert seen and seen[0]["options"] == ["a", "b"] and seen[0]["recommended"] == "a"
    assert seen[0]["choice"] == "weighting"
    assert choice.taken == "b"
    assert choice.settled_by is Settlement.HUMAN
    assert summary.records[0].settlement is Settlement.HUMAN


def test_an_answerer_that_returns_nothing_leaves_a_default_not_a_human_answer():
    """Silence is not consent. A question nobody answered in time stays at the agent's
    proposal and is recorded as a default, so the record says nobody decided it."""
    choice = _choice(ChoiceKind.VALUE, name="weighting", taken="a", alternatives=["b"])
    manifest = _manifest_with(choice)
    console, _ = _console()

    summary = run_hitl(manifest, [_ask(choice)], answerer=lambda payload: None, console=console)

    assert choice.taken == "a"
    assert choice.settled_by is Settlement.DEFAULT
    assert summary.defaulted and not summary.answered_by_human


def test_an_answer_matching_no_option_is_kept_on_the_record_but_not_applied():
    """Words that name none of the options cannot be bound to a value. They are kept, so a
    reader sees what the person wanted, and the choice stays a default."""
    choice = _choice(
        ChoiceKind.VALUE, name="weighting", taken="population-weighted",
        alternatives=["area-weighted"],
    )
    manifest = _manifest_with(choice)
    console, _ = _console()

    run_hitl(
        manifest, [_ask(choice)],
        answerer=lambda payload: "neither, weight by exposure", console=console,
    )

    assert choice.settled_by is Settlement.DEFAULT
    assert any("neither, weight by exposure" in note for note in manifest.notes)



def test_a_choice_whose_values_are_lists_can_be_asked_with_its_consequence():
    """A list-valued option cannot key a dict, and the one choice a live run escalated was
    exactly that: which loss columns count as flood exposure. The question and its consequence
    must agree on identity without the raw value ever having to be hashable."""
    from beacon.hitl.model import build_question, consequence_always_in_count, consequence_impacts, option_key

    choice = _choice(
        ChoiceKind.VALUE, name="components", taken=["CFLD", "IFLD"], alternatives=[["CFLD"], ["IFLD"]],
    )
    consequence = Consequence(
        per_alternative={
            option_key(["CFLD", "IFLD"]): ["a", "b", "c"],
            option_key(["CFLD"]): ["a", "b", "d"],
            option_key(["IFLD"]): ["a", "e", "f"],
        },
    )

    question = build_question(_ask(choice), choice, None, consequence)
    impacts = consequence_impacts(question)

    assert question.options == [["CFLD", "IFLD"], ["CFLD"], ["IFLD"]]
    assert [i.alternative for i in impacts] == [["CFLD"], ["IFLD"]]
    assert impacts[0].entering == ["d"] and impacts[0].leaving == ["c"]
    assert consequence_always_in_count(question) == 1
    assert option_key(["a", ["b", 1]]) == ("a", ("b", 1)) and option_key("x") == "x"


def test_a_question_the_analysis_cannot_act_on_says_so_before_it_is_answered(tmp_path):
    """Would fail by letting a person pick a threshold and believe they changed the answer.

    Observed on two live runs: a choice escalated after the analysis had finished, answered,
    recomputed under the answer, and the delivered number was the agent's own to the last
    digit, because the code never read that choice. The run said so afterwards; a person
    deserves to know before they spend a decision on it.
    """
    from beacon.agent.verify import Decision
    from beacon.hitl.model import build_question
    from beacon.manifest import Choice, ChoiceKind, Settlement

    choice = Choice(stage="analyst", name="cut", taken=0.8, alternatives=[0.5],
                    kind=ChoiceKind.VALUE, settled_by=Settlement.HUMAN, rationale="where to cut")
    decision = Decision(choice="cut", route="ask", basis="value-laden")

    acts = build_question(decision, choice, None, acts_on_answer=True)
    inert = build_question(decision, choice, None, acts_on_answer=False)

    assert acts.inert_warning == ""
    assert "never reads this choice" in inert.inert_warning
    assert "still worth answering" in inert.inert_warning


def test_run_hitl_marks_a_question_whose_choice_the_code_never_binds(tmp_path):
    """Would fail by warning on every question, or on none, instead of the unbound ones."""
    from beacon.agent.verify import Decision
    from beacon.hitl.session import run_hitl
    from beacon.manifest import Choice, ChoiceKind, Manifest, Settlement

    manifest = Manifest(prompt="which tracts")
    for name in ("bound_one", "loose_one"):
        manifest.record_choice(Choice(
            stage="analyst", name=name, taken="a", alternatives=["b"], kind=ChoiceKind.VALUE,
            settled_by=Settlement.DEFAULT, rationale="r", question=f"settle {name}?",
        ))
    decisions = [Decision(choice="bound_one", route="ask", basis="value-laden"),
                 Decision(choice="loose_one", route="ask", basis="value-laden")]
    seen: list[dict] = []

    def answerer(payload):
        seen.append(payload)
        return payload["recommended"]

    run_hitl(manifest, decisions, answerer=answerer,
             analysis_code="x = beacon_ws.choice('bound_one', 'a')")

    by_choice = {p["choice"]: p for p in seen}
    assert by_choice["bound_one"]["acts_on_answer"] is True
    assert by_choice["bound_one"]["note"] is None
    assert by_choice["loose_one"]["acts_on_answer"] is False
    assert "never reads this choice" in by_choice["loose_one"]["note"]
