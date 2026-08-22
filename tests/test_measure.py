"""Tests for beacon.measure.sensitivity: the Jaccard-shift metric and the noise floor
built on top of it.

jaccard_shift is the single number the rest of the sensitivity analysis is built on, so
its boundary behaviour (identical sets, disjoint sets, the empty case) and its general
formula both get checked directly. noise_floor is checked against two deterministic
resample functions rather than anything random, so the expected numbers are exact.
"""

from __future__ import annotations

import pytest

from beacon.measure.sensitivity import jaccard_shift, noise_floor


def test_jaccard_shift_identical_sets_is_zero():
    """Two identical priority sets must show zero shift, or a no-op change to the
    inputs would be reported as if it moved the answer."""
    a = {"tract_001", "tract_002", "tract_003"}
    assert jaccard_shift(a, a) == 0.0


def test_jaccard_shift_disjoint_sets_is_one():
    """Two completely disjoint priority sets are as different as two sets can be and
    must report the ceiling value of 1.0."""
    a = {"tract_001", "tract_002", "tract_003"}
    b = {"tract_004", "tract_005", "tract_006"}
    assert jaccard_shift(a, b) == 1.0


def test_jaccard_shift_two_empty_sets_is_zero():
    """An empty union is a degenerate case; it must return 0.0 rather than raise a
    divide-by-zero, since two empty priority sets have not disagreed about anything."""
    assert jaccard_shift([], []) == 0.0


def test_jaccard_shift_equal_size_sets_differing_by_c_members():
    """For two same-size top-k sets differing in c members, the shift must equal
    2c/(k+c) exactly: this is the formula the noise floor's magnitude depends on."""
    k, c = 4, 1
    a = {"1", "2", "3", "4"}
    b = {"1", "2", "3", "5"}  # 3 shared, 1 swapped on each side
    assert jaccard_shift(a, b) == pytest.approx(2 * c / (k + c))

    k, c = 5, 2
    a2 = {"1", "2", "3", "4", "5"}
    b2 = {"1", "2", "3", "6", "7"}  # 3 shared, 2 swapped on each side
    assert jaccard_shift(a2, b2) == pytest.approx(2 * c / (k + c))


def test_noise_floor_is_zero_when_resample_always_reproduces_the_baseline():
    """If every resample within the data's margin of error reproduces the baseline
    priority set exactly, the measured floor must be zero and every draw identical --
    anything else would mean the quantile or identical-share bookkeeping is wrong."""
    baseline = ["tract_001", "tract_002", "tract_003"]

    result = noise_floor(baseline, lambda i: baseline, draws=20)

    assert result["floor"] == 0.0
    assert result["identical_share"] == 1.0


def test_noise_floor_is_one_when_resample_always_returns_a_disjoint_set():
    """If every resample returns a completely different priority set, the floor must
    reflect that maximal, consistent shift rather than averaging it toward the middle."""
    baseline = ["tract_001", "tract_002", "tract_003"]
    disjoint = ["tract_099", "tract_098", "tract_097"]

    result = noise_floor(baseline, lambda i: disjoint, draws=20)

    assert result["floor"] == 1.0
    assert result["identical_share"] == 0.0
