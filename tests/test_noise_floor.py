"""Tests for beacon.measure.noise_floor: the SVI noise-floor resampler and its validity gate.

Every test below drives ``_resampler_from_frame`` and ``_measure_from_resampler`` directly with a
synthetic, internally consistent E_/M_/EP_/EPL_ frame built by ``_make_frame``, rather than
fetching from the CDC service, per this module's own requirement that the validity gate and the
resampling math be testable offline. Only ``test_live_measure_floor_harris_county`` touches the
network, and it is gated behind ``BEACON_RUN_NETWORK_TESTS``, matching the convention at the top
of ``tests/test_paging.py``.
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import pandas as pd
import pytest

from beacon.measure.noise_floor import (
    ValidityGateError,
    _measure_from_resampler,
    _resampler_from_frame,
)


def _make_frame(
    n: int,
    var_names: Sequence[str],
    *,
    moe: float,
    denom: float = 1000.0,
    seed: int = 12345,
    drop_evidence_for: Sequence[str] = (),
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build a synthetic, internally consistent SVI-shaped frame for offline tests.

    ``E_``/``EP_``/``EPL_`` are generated so that ``sum(EPL_)`` equals ``SPL_THEMES`` and the
    county-relative rank of that sum equals ``RPL_THEMES`` exactly, so the validity gate passes
    by construction; a test that needs a specific gate failure corrupts ``SPL_THEMES`` or
    ``RPL_THEMES`` on the returned frame afterward rather than building an inconsistent frame
    from scratch. A variable named in ``drop_evidence_for`` keeps its ``EPL_`` column (it still
    counts toward ``SPL_THEMES``) but has no ``E_``/``M_``/``EP_`` columns, so the resampler must
    hold it fixed rather than perturb it.
    """
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {"FIPS": [f"48201{i:06d}" for i in range(n)]}
    epl_cols: list[str] = []
    spl = np.zeros(n)
    for v in var_names:
        e = rng.uniform(50.0, 500.0, size=n)
        ep = np.round(100.0 * e / denom, 1)  # published, as CDC's are, to one decimal
        epl = np.round(pd.Series(ep).rank(pct=True, na_option="keep").to_numpy(), 4)
        if v not in drop_evidence_for:
            data[f"E_{v}"] = e
            data[f"M_{v}"] = np.full(n, moe)
            data[f"EP_{v}"] = ep
        data[f"EPL_{v}"] = epl
        epl_cols.append(f"EPL_{v}")
        spl += epl
    data["SPL_THEMES"] = spl
    data["RPL_THEMES"] = pd.Series(spl).rank(pct=True).to_numpy()
    return pd.DataFrame(data), epl_cols, list(var_names)


def test_validity_gate_raises_when_recipe_does_not_reproduce_the_sum():
    """A frame whose published SPL_THEMES does not equal sum(EPL_) must be refused outright: a
    floor computed on top of it would be a number nobody checked."""
    df, epl_cols, var_names = _make_frame(20, ["A", "B"], moe=50.0)
    df["SPL_THEMES"] = df["SPL_THEMES"] + 5.0  # break the recipe; ordering is left untouched

    with pytest.raises(ValidityGateError):
        _resampler_from_frame(df, epl_cols, var_names, k=5, seed=0)


def test_validity_gate_raises_on_ordering_mismatch():
    """A frame where the recipe reproduces SPL_THEMES exactly but the county-relative ranking
    disagrees with the published RPL_THEMES must also be refused; passing the recipe check alone
    is not enough to trust the reconstruction."""
    df, epl_cols, var_names = _make_frame(20, ["A", "B"], moe=50.0)
    df["RPL_THEMES"] = 1.0 - df["RPL_THEMES"]  # reverse the published ordering exactly

    with pytest.raises(ValidityGateError):
        _resampler_from_frame(df, epl_cols, var_names, k=5, seed=0)


def test_zero_margins_give_a_floor_of_exactly_zero():
    """If every variable's margin of error is zero, every draw perturbs E_ by exactly zero and
    must reproduce the published EP_ and EPL_ values exactly, so the top-k set never moves and the
    floor must be exactly 0.0 with every draw identical to baseline."""
    df, epl_cols, var_names = _make_frame(30, ["A", "B", "C"], moe=0.0)
    resample, meta = _resampler_from_frame(df, epl_cols, var_names, k=10, seed=0)

    result = _measure_from_resampler(meta["baseline_top"], resample, draws=50)

    assert result["floor"] == 0.0
    assert result["identical_share"] == 1.0


def test_large_margins_give_a_large_floor():
    """Margins an order of magnitude larger than the estimates they bound turn the resampled
    top-k into something close to a random subset each draw, so the floor must be large and
    clearly distinguishable from the zero-margin case above rather than merely nonzero."""
    df, epl_cols, var_names = _make_frame(40, ["A", "B", "C"], moe=5000.0)
    resample, meta = _resampler_from_frame(df, epl_cols, var_names, k=10, seed=0)

    result = _measure_from_resampler(meta["baseline_top"], resample, draws=300)

    assert result["floor"] > 0.5


def test_variables_perturbed_is_reported_against_variables_total():
    """A variable with an EPL_ column but no matched E_/M_/EP_ triple is held fixed rather than
    perturbed, and the resampler's meta must say so: this ratio is what makes the floor a lower
    bound rather than the whole answer."""
    df, epl_cols, var_names = _make_frame(
        20, ["A", "B", "C", "D"], moe=50.0, drop_evidence_for=["D"]
    )

    _resample, meta = _resampler_from_frame(df, epl_cols, var_names, k=5, seed=0)

    assert meta["variables_perturbed"] == 3
    assert meta["variables_total"] == 4


def test_same_seed_reproduces_the_same_floor():
    """Two independently built resamplers from the same frame and the same seed must produce
    bit-identical distributions, because each draw is seeded from (seed, i) rather than from a
    generator whose state depends on the order calls happened to arrive in."""
    df, epl_cols, var_names = _make_frame(30, ["A", "B", "C"], moe=80.0)

    resample_a, meta_a = _resampler_from_frame(df, epl_cols, var_names, k=8, seed=42)
    resample_b, meta_b = _resampler_from_frame(df, epl_cols, var_names, k=8, seed=42)
    result_a = _measure_from_resampler(meta_a["baseline_top"], resample_a, draws=100)
    result_b = _measure_from_resampler(meta_b["baseline_top"], resample_b, draws=100)

    assert result_a == result_b


def test_different_seed_gives_a_different_floor():
    """A different seed on the same frame draws different noise and must land on a different
    floor; if it did not, the seed parameter would not actually be controlling anything."""
    df, epl_cols, var_names = _make_frame(30, ["A", "B", "C"], moe=80.0)

    resample_a, meta_a = _resampler_from_frame(df, epl_cols, var_names, k=8, seed=42)
    resample_c, meta_c = _resampler_from_frame(df, epl_cols, var_names, k=8, seed=999)
    result_a = _measure_from_resampler(meta_a["baseline_top"], resample_a, draws=100)
    result_c = _measure_from_resampler(meta_c["baseline_top"], resample_c, draws=100)

    assert result_a["floor"] != result_c["floor"]


def _zero_tract_frame(
    *, with_total: bool, strong: bool
) -> tuple[pd.DataFrame, list[str], list[str], str]:
    """Thirty tracts on three variables; the first publishes 0% on AGE17 and the highest POV150.

    With ``strong`` it also has the highest UNEMP, which puts it in the published top ten; without,
    its UNEMP sits at the county's 60th percentile, which leaves it out of the top five unless a
    nonzero AGE17 draw lifts it in. Only that tract's AGE17 estimate carries a margin, so it is the
    one source of noise. ``E_TOTPOP``, the total AGE17 is a share of, is present only when
    ``with_total`` is set.
    """
    n = 30
    rng = np.random.default_rng(7)
    fips = [f"06097{i:06d}" for i in range(n)]
    e = {v: rng.uniform(50.0, 500.0, size=n) for v in ("AGE17", "POV150", "UNEMP")}
    e["AGE17"][0] = 0.0
    e["POV150"][0] = 900.0
    e["UNEMP"][0] = 900.0 if strong else float(np.quantile(e["UNEMP"][1:], 0.6))
    data: dict[str, object] = {"FIPS": fips}
    for v, est in e.items():
        data[f"E_{v}"] = est
        data[f"M_{v}"] = np.where(np.arange(n) == 0, 500.0, 0.0) if v == "AGE17" else np.zeros(n)
        data[f"EP_{v}"] = np.round(100.0 * est / 1000.0, 1)
    if with_total:
        data["E_TOTPOP"] = np.full(n, 1000.0)
    df = pd.DataFrame(data)
    var_names = ["AGE17", "POV150", "UNEMP"]
    epl_cols = [f"EPL_{v}" for v in var_names]
    for v in var_names:
        df[f"EPL_{v}"] = np.round(df[f"EP_{v}"].rank(pct=True), 4)
    df["SPL_THEMES"] = df[epl_cols].sum(axis=1)
    df["RPL_THEMES"] = df["SPL_THEMES"].rank(pct=True)
    return df, epl_cols, var_names, fips[0]


def test_a_published_zero_percentage_stays_in_the_ranking():
    """A tract that publishes 0% on one variable has a valid published index and must stay
    rankable in every draw. Here that tract is in the published top ten; with no margins anywhere,
    every draw must reproduce that top ten exactly, the zero-percentage tract included."""
    df, epl_cols, var_names, zero_tract = _zero_tract_frame(with_total=False, strong=True)
    df["M_AGE17"] = 0.0
    resample, meta = _resampler_from_frame(df, epl_cols, var_names, k=10, seed=0)
    assert zero_tract in meta["baseline_top"]

    result = _measure_from_resampler(meta["baseline_top"], resample, draws=20)

    assert result["floor"] == 0.0


def test_a_zero_percentage_is_perturbed_over_the_total_the_file_carries():
    """Where the file publishes the total a percentage is computed over, a tract at 0% is
    perturbed over that total and can rise into the top-k; without the total its published 0% is
    held and it never does."""
    df, epl_cols, var_names, zero_tract = _zero_tract_frame(with_total=True, strong=False)
    resample, meta = _resampler_from_frame(df, epl_cols, var_names, k=5, seed=0)
    assert zero_tract not in meta["baseline_top"]
    assert meta["denominators_from_totals"] == 1
    assert any(zero_tract in resample(i) for i in range(40))

    df_held, epl_cols, var_names, zero_tract = _zero_tract_frame(with_total=False, strong=False)
    resample_held, meta_held = _resampler_from_frame(df_held, epl_cols, var_names, k=5, seed=0)
    assert meta_held["percentages_held"] == 1
    assert not any(zero_tract in resample_held(i) for i in range(40))


def test_zero_margins_reproduce_a_nationally_ranked_index():
    """Published EPL_ values are national percentile ranks, not ranks within the county. With
    every margin at zero the draws must still reproduce the published top-k exactly; re-ranking
    the percentages within the county would change the sums and move the set with no noise."""
    df, epl_cols, var_names = _make_frame(40, ["A", "B", "C"], moe=0.0)
    for v in var_names:
        # A monotone but non-uniform national curve, published to four decimals as CDC does.
        df[f"EPL_{v}"] = np.round((df[f"EP_{v}"] / 50.0) ** 3, 4)
    df["SPL_THEMES"] = df[epl_cols].sum(axis=1)
    df["RPL_THEMES"] = df["SPL_THEMES"].rank(pct=True)
    resample, meta = _resampler_from_frame(df, epl_cols, var_names, k=10, seed=0)

    result = _measure_from_resampler(meta["baseline_top"], resample, draws=20)

    assert result["floor"] == 0.0


def test_row_order_does_not_change_the_draws():
    """A service can return the same rows in a different order. The draws must depend on the
    seed and the data only, so a shuffled frame gives identical draws and an identical floor."""
    df, epl_cols, var_names = _make_frame(30, ["A", "B", "C"], moe=80.0)
    shuffled = df.sample(frac=1.0, random_state=3).reset_index(drop=True)

    resample_a, meta_a = _resampler_from_frame(df, epl_cols, var_names, k=8, seed=5)
    resample_b, meta_b = _resampler_from_frame(shuffled, epl_cols, var_names, k=8, seed=5)

    assert meta_a["baseline_top"] == meta_b["baseline_top"]
    assert all(resample_a(i) == resample_b(i) for i in range(30))


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("BEACON_RUN_NETWORK_TESTS"),
    reason="set BEACON_RUN_NETWORK_TESTS=1 to run live tests",
)
def test_live_measure_floor_harris_county():
    """A small live draw count against the real CDC service: checks the gate passes and the
    distribution has the shape measure_floor promises. The exact published numbers a full
    1000-draw run reports are verified as a one-off manual check, not pinned here, because the
    service's own SVI release can update independently of this test suite."""
    from beacon.measure.noise_floor import measure_floor

    result = measure_floor("48201", k=20, draws=50, seed=0)

    assert 0 < result["variables_perturbed"] <= result["variables_total"]
    assert 0.0 <= result["floor"] <= 1.0
    assert 0.0 <= result["identical_share"] <= 1.0
    assert result["is_lower_bound"] is True
