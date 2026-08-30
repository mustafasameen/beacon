"""The equity spread, wired into the run rather than living beside it.

The module existed with no consumer but its own test: a paper section named the measurement
while nothing computed it on a real run. These tests drive the orchestrate-level wiring with a
synthetic SVI frame and a synthetic sweep, which is the same seam the noise floor's own tests
use, and they hold the wiring to the unit discipline the gate learned the hard way: exclusion
is a share of a group's population, its margin is the same share under resampling, and no
Jaccard number gets compared to either.
"""

from __future__ import annotations

import pandas as pd

from beacon.agent.orchestrate import _equity_lines, measure_equity_for
from beacon.agent.replay import ReplayResult, Sweep
from beacon.manifest import Manifest


def _tract(i: int) -> str:
    return f"120860000{i:02d}"


def _frame() -> pd.DataFrame:
    """Six tracts with published group counts, SVI-frame column names."""
    return pd.DataFrame(
        {
            "FIPS": [_tract(i) for i in range(6)],
            "E_TOTPOP": [100, 100, 100, 100, 100, 100],
            # The minority population lives in tracts 0-2; the elderly in 3-5. A selection of
            # {0,1,2} excludes none of the first group and all of the second, and vice versa,
            # so which group the answer reaches is decided entirely by the choice.
            "E_MINRTY": [80, 80, 80, 0, 0, 0],
            "E_AGE65": [0, 0, 0, 60, 60, 60],
        }
    )


def _sweep() -> Sweep:
    rows = []
    for level, selected in (("a", [0, 1, 2]), ("b", [3, 4, 5])):
        rows.append(
            ReplayResult(
                assignment={"reading": level},
                ranking=pd.DataFrame({"unit": [_tract(i) for i in selected]}),
                ok=True,
            )
        )
    return Sweep(factor_names=["reading"], design=[["a"], ["b"]], results=rows)


def _resample(i: int) -> list[str]:
    """Data noise that never moves the set: the same three tracts every draw."""
    return [_tract(0), _tract(1), _tract(2)]


def test_exclusion_is_measured_across_choices_and_under_noise_in_the_same_units():
    manifest = Manifest(run_id="t", prompt="p")

    equity = measure_equity_for(
        manifest, sweep=_sweep(), k=3, frame=_frame(), resample=_resample, noise_draws=20
    )

    assert equity is not None
    across = {g.group: g for g in equity["across_choices"].groups}
    noise = {g.group: g for g in equity["under_noise"].groups}

    # Across the two readings, each group's exclusion swings the full range.
    assert across["E_MINRTY"].lowest == 0.0 and across["E_MINRTY"].highest == 1.0
    assert across["E_AGE65"].lowest == 0.0 and across["E_AGE65"].highest == 1.0
    # Under noise that never moves the set, exclusion does not move either.
    assert noise["E_MINRTY"].spread == 0.0
    assert noise["E_AGE65"].spread == 0.0


def test_the_report_names_the_groups_the_choices_decide_about():
    manifest = Manifest(run_id="t", prompt="p")
    equity = measure_equity_for(
        manifest, sweep=_sweep(), k=3, frame=_frame(), resample=_resample, noise_draws=10
    )
    text = "\n".join(_equity_lines(equity))

    assert "minority residents" in text and "residents 65 and over" in text
    assert "decided by the analysis" in text
    assert "jaccard" not in text.lower(), "no set distance may appear beside population shares"


def test_non_tract_units_are_refused_with_the_reason_on_the_record():
    manifest = Manifest(run_id="t", prompt="p")
    sweep = Sweep(
        factor_names=["reading"],
        design=[["a"]],
        results=[
            ReplayResult(
                assignment={"reading": "a"},
                ranking=pd.DataFrame({"unit": ["hospital-1", "hospital-2"]}),
                ok=True,
            )
        ],
    )

    equity = measure_equity_for(
        manifest, sweep=sweep, k=2, frame=_frame(), resample=_resample
    )

    assert equity is None
    assert any("do not carry one" in n for n in manifest.notes)


def test_missing_frame_means_no_measurement_not_a_crash():
    manifest = Manifest(run_id="t", prompt="p")
    assert (
        measure_equity_for(manifest, sweep=_sweep(), k=3, frame=None, resample=None) is None
    )
