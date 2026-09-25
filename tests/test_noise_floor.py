"""Tests for beacon.measure.noise_floor: a run's own floor from replays on a resampled SVI layer.

Everything here runs offline on synthetic layers shaped like the staged CDC SVI layer: percentages
to one decimal, ranks to four, theme sums of the ranks, flags, counts with margins, and a -999
cell. The replay is a stand-in that ranks the layer, so the tests pin the resampling and the floor,
not any particular analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beacon.measure.noise_floor import (
    ValidityGateError,
    check_published_index,
    floor_from_replays,
    perturb_svi_layer,
)

_LAYER_VARS = {"POV150": 1, "AGE65": 2, "MINRTY": 3}


def _svi_layer(n: int = 40, *, margin: float = 3.0, seed: int = 11) -> pd.DataFrame:
    """A staged-layer-shaped frame on three index variables, one per theme, published as CDC does:
    percentages to one decimal, ranks to four, theme sums of the ranks, flags at the 90th percentile,
    counts with their own margins, and one unpublished (-999) cell."""
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {"FIPS": [f"06097{i:06d}" for i in range(n)]}
    for v in _LAYER_VARS:
        ep = np.round(rng.uniform(0.0, 60.0, size=n), 1)
        ep[:3] = 0.0
        data[f"EP_{v}"] = ep
        data[f"MP_{v}"] = np.full(n, margin)
        data[f"EPL_{v}"] = np.round((ep / 60.0) ** 2, 4)
        data[f"F_{v}"] = (data[f"EPL_{v}"] >= 0.9).astype(int)
        data[f"E_{v}"] = np.round(ep * 20).astype(int)
        data[f"M_{v}"] = np.full(n, 40, dtype=int)
    df = pd.DataFrame(data)
    for v, t in _LAYER_VARS.items():
        df[f"SPL_THEME{t}"] = df[f"EPL_{v}"]
        df[f"RPL_THEME{t}"] = np.round(df[f"SPL_THEME{t}"].rank(pct=True), 4)
        df[f"F_THEME{t}"] = df[f"F_{v}"]
    df["SPL_THEMES"] = df[[f"EPL_{v}" for v in _LAYER_VARS]].sum(axis=1)
    df["RPL_THEMES"] = np.round(df["SPL_THEMES"].rank(pct=True), 4)
    df["F_TOTAL"] = df[[f"F_{v}" for v in _LAYER_VARS]].sum(axis=1)
    df.loc[5, "EP_AGE65"] = -999.0
    return df


def _zeroed(layer: pd.DataFrame) -> pd.DataFrame:
    zeroed = layer.copy()
    for c in layer.columns:
        if c.startswith("M_") or c.startswith("MP_"):
            zeroed[c] = 0
    return zeroed


def _values(layer: pd.DataFrame) -> list[str]:
    return [c for c in layer.columns if not (c.startswith("M_") or c.startswith("MP_"))]


def test_a_zero_margin_draw_returns_the_published_layer_exactly():
    layer = _svi_layer()
    drawn = perturb_svi_layer(_zeroed(layer), seed=0, draw=7)
    assert drawn[_values(layer)].equals(layer[_values(layer)])


def test_a_draw_does_not_depend_on_row_order():
    layer = _svi_layer()
    shuffled = layer.sample(frac=1.0, random_state=2)
    a = perturb_svi_layer(layer, seed=0, draw=4)
    b = perturb_svi_layer(shuffled, seed=0, draw=4).loc[layer.index]
    assert a[_values(layer)].equals(b[_values(layer)])


def test_a_draw_keeps_missing_values_ranges_and_theme_sums():
    layer = _svi_layer()
    drawn = perturb_svi_layer(layer, seed=0, draw=1)
    assert drawn.loc[5, "EP_AGE65"] == -999.0
    for v in _LAYER_VARS:
        ep = drawn[f"EP_{v}"].replace(-999, np.nan)
        assert ep.min() >= 0.0 and ep.max() <= 100.0
        assert drawn[f"EPL_{v}"].between(0.0, 1.0).all()
    total = drawn[[f"EPL_{v}" for v in _LAYER_VARS]].sum(axis=1)
    assert np.allclose(drawn["SPL_THEMES"], total)
    assert (drawn["EP_POV150"] != layer["EP_POV150"]).any()


def test_a_published_zero_percentage_can_move():
    layer = _svi_layer(margin=5.0)
    moved = any(perturb_svi_layer(layer, seed=0, draw=i).loc[0, "EP_POV150"] > 0 for i in range(10))
    assert moved


def _top_by(column: str, k: int = 8):
    def replay(layer: pd.DataFrame):
        return list(layer.sort_values([column, "FIPS"], ascending=[False, True])["FIPS"].head(k))
    return replay


def test_the_floor_of_an_answer_ranked_by_the_index_is_positive():
    layer = _svi_layer(margin=6.0)
    replay = _top_by("RPL_THEMES")
    result = floor_from_replays(replay, layer, replay(layer), draws=60, seed=0)
    assert result["floor"] > 0.0
    assert result["standard_error"] > 0.0


def test_the_floor_is_zero_when_margins_are_zero_or_the_answer_reads_no_svi():
    layer = _svi_layer(margin=6.0)
    by_index = _top_by("RPL_THEMES")
    zero = floor_from_replays(by_index, _zeroed(layer), by_index(layer), draws=20, seed=0)
    assert zero["floor"] == 0.0
    fixed = ["x1", "x2", "x3"]
    result = floor_from_replays(lambda _layer: fixed, layer, fixed, draws=20, seed=0)
    assert result["floor"] == 0.0


def test_no_floor_when_the_replay_does_not_reproduce_the_delivered_answer():
    layer = _svi_layer()
    with pytest.raises(ValidityGateError):
        floor_from_replays(_top_by("RPL_THEMES"), layer, ["not", "the", "answer"], draws=5, seed=0)


def test_the_gate_passes_a_layer_that_reproduces_its_published_index():
    gate = check_published_index(_svi_layer())
    assert gate["recipe_max_abs_diff"] <= 1e-9
    assert gate["ordering_spearman"] >= 0.9999


def test_the_gate_refuses_a_layer_whose_ranks_do_not_sum_to_spl_themes():
    layer = _svi_layer()
    layer["SPL_THEMES"] = layer["SPL_THEMES"] + 0.5
    with pytest.raises(ValidityGateError):
        check_published_index(layer)


def test_the_gate_refuses_a_layer_whose_order_disagrees_with_rpl_themes():
    layer = _svi_layer()
    layer["RPL_THEMES"] = 1.0 - layer["RPL_THEMES"]
    with pytest.raises(ValidityGateError):
        check_published_index(layer)


def test_the_gate_refuses_a_layer_without_the_index():
    with pytest.raises(ValidityGateError):
        check_published_index(_svi_layer().drop(columns=["SPL_THEMES"]))


def test_the_same_seed_gives_the_same_floor_and_another_seed_a_different_one():
    layer = _svi_layer(margin=6.0)
    replay = _top_by("RPL_THEMES")
    a = floor_from_replays(replay, layer, replay(layer), draws=40, seed=1)
    b = floor_from_replays(replay, layer, replay(layer), draws=40, seed=1)
    c = floor_from_replays(replay, layer, replay(layer), draws=40, seed=2)
    assert a["floor"] == b["floor"] and a["draw_top_k"] == b["draw_top_k"]
    assert a["floor"] != c["floor"]


def test_the_floor_does_not_depend_on_how_many_workers_replay_it():
    layer = _svi_layer(margin=6.0)
    replay = _top_by("RPL_THEMES")
    serial = floor_from_replays(replay, layer, replay(layer), draws=30, seed=0, workers=1)
    parallel = floor_from_replays(replay, layer, replay(layer), draws=30, seed=0, workers=3)
    assert serial["shifts"] == parallel["shifts"] and serial["draw_top_k"] == parallel["draw_top_k"]
