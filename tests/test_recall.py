"""Noticing when a run hits the same wall twice.

A failed tool call is a normal event and the loop continues past it, which is right. What was
missing is memory: the same call fails, the same message returns, and nothing tells the agent it
has been here before, so a run can spend a third of its budget rediscovering one broken endpoint.
"""

from __future__ import annotations

from beacon.agent.recall import Recall, shape_of


def test_the_first_attempts_are_left_exactly_as_the_tool_wrote_them():
    """An agent retrying once after reading an error is the behaviour we want, not a problem."""
    recall = Recall()

    assert recall.note("fetch", "service unavailable") == "service unavailable"
    assert recall.note("fetch", "service unavailable") == "service unavailable"


def test_a_third_identical_failure_says_so_and_says_what_to_do():
    recall = Recall()
    for _ in range(2):
        recall.note("fetch", "service unavailable")

    third = recall.note("fetch", "service unavailable")

    assert third.startswith("service unavailable"), "the original message must survive intact"
    assert "attempt 3" in third
    assert "Repeating it will not work" in third
    assert "change the approach" in third


def test_numbers_inside_an_error_do_not_make_it_a_different_failure():
    """Errors carry row counts, ids and timings that differ every time while the failure is
    identical. Comparing the raw text would let a loop run unnoticed."""
    recall = Recall()
    recall.note("fetch", "returned 466 rows, expected a geometry")
    recall.note("fetch", "returned 12 rows, expected a geometry")

    third = recall.note("fetch", "returned 8891 rows, expected a geometry")

    assert "attempt 3" in third


def test_two_genuinely_different_failures_stay_separate():
    """Check the checker: collapsing distinct failures would tell the agent it is looping when
    it is making progress through different problems."""
    recall = Recall()
    for _ in range(3):
        recall.note("fetch", "service unavailable")

    other = recall.note("fetch", "no such parameter 'where'")

    assert "attempt" not in other


def test_the_same_message_from_a_different_tool_is_a_different_failure():
    recall = Recall()
    for _ in range(3):
        recall.note("fetch", "not found")

    assert "attempt" not in recall.note("inspect", "not found")


def test_a_repeat_mentions_the_other_walls_hit_with_the_same_tool():
    """"Try something else" is only actionable if the agent can see what else it has tried."""
    recall = Recall()
    recall.note("fetch", "no such parameter 'where'")
    for _ in range(3):
        recall.note("fetch", "service unavailable")

    latest = recall.note("fetch", "service unavailable")

    assert "1 other distinct failure" in latest


def test_the_run_record_can_report_what_repeated():
    recall = Recall()
    recall.note("fetch", "down")
    recall.note("fetch", "down")
    recall.note("inspect", "once only")

    repeated = recall.repeated

    assert len(repeated) == 1
    assert next(iter(repeated.values())) == 2


def test_the_shape_ignores_whitespace_and_length():
    """One enormous traceback must not dominate the comparison, and reflowed text is the same
    failure."""
    assert shape_of("run_code", "a  b\n c") == shape_of("run_code", "a b c")
    assert shape_of("run_code", "x" * 5000) == shape_of("run_code", "x" * 6000)
