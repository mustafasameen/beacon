"""The sweep table records each configuration's number when the answer is a single number."""

import pandas as pd

from beacon.agent.orchestrate import sweep_table_rows
from beacon.agent.replay import ReplayResult


def _quantity(assignment, value):
    frame = pd.DataFrame({"unit": ["(the answer)"], "score": [value]})
    return ReplayResult(assignment=assignment, ranking=frame, ok=True, value=value)


def test_a_single_number_answer_records_the_number_each_configuration_produced():
    rows = sweep_table_rows([_quantity({"zone": "A"}, 9.0), _quantity({"zone": "AE"}, 11.0)], k=20)
    assert [r["answer_value"] for r in rows] == [9.0, 11.0]
    assert rows[0]["top_k"] == "(the answer)"


def test_a_ranking_keeps_its_table_unchanged():
    frame = pd.DataFrame({"unit": ["a", "b", "c"], "score": [3, 2, 1]})
    rows = sweep_table_rows([ReplayResult(assignment={"w": 1}, ranking=frame, ok=True)], k=2)
    assert rows == [{"w": 1, "ok": True, "top_k": "a|b"}]
