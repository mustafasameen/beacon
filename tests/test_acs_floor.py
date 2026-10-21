"""ACS margins: requested with every estimate, resampled in the noise floor beside the SVI layer.

Every table here is synthetic: invented variable codes shaped like ACS codes, invented tracts and
numbers. The SVI-shaped layer reuses the noise-floor tests' own builder.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

from beacon.agent import orchestrate
from beacon.agent.orchestrate import measure_run_floor
from beacon.manifest import Manifest
from beacon.measure.noise_floor import (
    ValidityGateError,
    estimate_margin_pairs,
    floor_from_layers,
    floor_from_replays,
    perturb_estimates,
    usable_margin_count,
)
from beacon.sources import base
from beacon.sources.census_acs import MAX_VARIABLES, AmericanCommunitySurvey, with_margins
from tests.test_noise_floor import _svi_layer, _zeroed

# -- (a) the source asks for every estimate's margin -----------------------------------------


@pytest.fixture
def acs(monkeypatch, tmp_path):
    monkeypatch.setenv("CENSUS_API_KEY", "made-up-key")
    return AmericanCommunitySurvey(cache_dir=tmp_path)


def test_each_estimate_is_requested_with_its_margin(acs):
    _url, query = acs.build_request(
        state="99", variables=["NAME", "B91234_001E", "DP91_0001PE", "S9123_C01_004E"]
    )

    assert query["get"].split(",") == [
        "NAME", "B91234_001E", "B91234_001M", "DP91_0001PE", "DP91_0001PM",
        "S9123_C01_004E", "S9123_C01_004M",
    ]


def test_a_margin_already_asked_for_is_not_asked_for_twice():
    assert with_margins(["B91234_001M", "B91234_001E", "GEO_ID"]) == [
        "B91234_001M", "B91234_001E", "GEO_ID",
    ]


def test_margins_stop_at_the_apis_variable_limit():
    estimates = [f"B91234_{i:03d}E" for i in range(1, 31)]

    requested = with_margins(estimates)

    assert len(requested) == MAX_VARIABLES
    assert "B91234_020M" in requested and "B91234_021M" not in requested


def test_a_margin_the_api_does_not_return_is_missing_never_zero(acs):
    variables = ["NAME", "B91234_001E", "B91234_002E", "B91234_003E"]
    body = [
        ["NAME", "B91234_001E", "B91234_001M", "B91234_002E", "B91234_002M", "B91234_003E",
         "state", "county", "tract"],
        ["Tract 1", "120", "35", "40", None, "7", "99", "001", "000100"],
        ["Tract 2", "90", "0", "15", "12", "3", "99", "001", "000200"],
    ]

    records = acs.parse(body, state="99", variables=variables).data

    assert [r["B91234_001M"] for r in records] == ["35", "0"], "published margins kept as sent"
    assert [r["B91234_002M"] for r in records] == [None, "12"], "a null margin stays missing"
    assert [r["B91234_003M"] for r in records] == [None, None], "an absent margin is missing"


# -- a margin the API does not know: ask again with the estimates alone ---------------------


def _response(status: int, body: object) -> requests.Response:
    """A response built as requests builds one, so raise_for_status behaves as it does live."""
    response = requests.Response()
    response.status_code = status
    response.url = "https://api.census.gov/data/2022/acs/acs5?get=made-up"
    response.encoding = "utf-8"
    response._content = (body if isinstance(body, str) else json.dumps(body)).encode()
    return response


def _fake_api(monkeypatch, answers: list[requests.Response]) -> list[dict]:
    """Serve the answers in order and return the query of every request made."""
    queries: list[dict] = []

    def fake_get(url, params=None, timeout=None, headers=None):
        queries.append(dict(params))
        return answers[min(len(queries), len(answers)) - 1]

    monkeypatch.setattr(base.requests, "get", fake_get)
    return queries


_UNKNOWN_MARGIN = "error: unknown variable 'B91234_001M'"
_ESTIMATES_ONLY = [
    ["NAME", "B91234_001E", "state", "county", "tract"],
    ["Made-up tract 1", "120", "99", "001", "000100"],
    ["Made-up tract 2", "90", "99", "001", "000200"],
]


def test_margins_can_be_left_out_of_a_request(acs):
    _url, query = acs.build_request(state="99", variables=["NAME", "B91234_001E"], margins=False)

    assert query["get"] == "NAME,B91234_001E"
    assert "margins" in acs.PARAMETERS


def test_an_unknown_margin_is_retried_once_with_the_estimates_alone(acs, monkeypatch):
    queries = _fake_api(
        monkeypatch, [_response(400, _UNKNOWN_MARGIN), _response(200, _ESTIMATES_ONLY)]
    )
    monkeypatch.setattr(acs, "optional", False)
    manifest = Manifest(run_id="t", prompt="t")

    payload = acs.fetch(manifest, state="99", county="001", variables=["NAME", "B91234_001E"])

    assert [q["get"] for q in queries] == ["NAME,B91234_001E,B91234_001M", "NAME,B91234_001E"]
    assert payload is not None and payload.n_records == 2
    assert [r["B91234_001E"] for r in payload.data] == ["120", "90"]
    assert [r["B91234_001M"] for r in payload.data] == [None, None], "missing, never zero"
    failed, arrived = manifest.fetches
    assert (failed.ok, failed.http_status, failed.recovered) == (False, 400, True)
    assert "unknown variable" in failed.error and arrived.ok
    assert manifest.failures == [] and manifest.sources_complete
    assert any("without margins" in note for note in manifest.notes)


def test_an_unknown_estimate_is_not_retried_without_margins(acs, monkeypatch):
    queries = _fake_api(monkeypatch, [_response(400, "error: unknown variable 'B99999_001E'")])
    manifest = Manifest(run_id="t", prompt="t")

    payload = acs.fetch(manifest, state="99", variables=["NAME", "B99999_001E"])

    assert payload is None
    assert len(queries) == 1, "the same request cannot succeed, and dropping margins would not help"
    assert [(f.ok, f.recovered) for f in manifest.fetches] == [(False, False)]


def test_a_request_that_asked_for_no_margins_is_not_retried(acs, monkeypatch):
    queries = _fake_api(monkeypatch, [_response(400, _UNKNOWN_MARGIN)])

    payload = acs.fetch(
        Manifest(run_id="t", prompt="t"), state="99", variables=["NAME", "B91234_001E"],
        margins=False,
    )

    assert payload is None and len(queries) == 1


def test_another_failure_is_retried_as_before_and_never_without_margins(acs, monkeypatch):
    queries = _fake_api(monkeypatch, [_response(503, "service unavailable")])
    monkeypatch.setattr(acs, "max_attempts", 3)
    monkeypatch.setattr(acs, "max_backoff", 0.0)
    manifest = Manifest(run_id="t", prompt="t")

    payload = acs.fetch(manifest, state="99", variables=["NAME", "B91234_001E"])

    assert payload is None
    assert [q["get"] for q in queries] == ["NAME,B91234_001E,B91234_001M"] * 3
    assert [f.attempts for f in manifest.fetches] == [3]


def test_an_http_failure_records_the_start_of_the_body(acs, monkeypatch):
    _fake_api(monkeypatch, [_response(404, "no such dataset")])
    monkeypatch.setattr(acs, "max_attempts", 1)
    manifest = Manifest(run_id="t", prompt="t")

    acs.fetch(manifest, state="99")

    assert "404" in manifest.fetches[0].error and "no such dataset" in manifest.fetches[0].error


def test_a_recorded_failure_never_carries_the_key_from_the_request_url(acs, monkeypatch):
    failed = _response(400, "error: something made up")
    failed.url = "https://api.census.gov/data/2022/acs/acs5?get=NAME&key=made-up-key&for=tract"
    _fake_api(monkeypatch, [failed])
    monkeypatch.setattr(acs, "max_attempts", 1)
    manifest = Manifest(run_id="t", prompt="t")

    acs.fetch(manifest, state="99")

    error = manifest.fetches[0].error
    assert "made-up-key" not in error and "key=[redacted]" in error and "400" in error


# -- (b) resampling any layer that publishes estimates with margins --------------------------


def _acs_table(n: int = 30, *, margin: int = 60, seed: int = 4, text: bool = True) -> pd.DataFrame:
    """A staged ACS-shaped table: counts and a percentage with margins, as the API sends them."""
    rng = np.random.default_rng(seed)
    counts = rng.integers(50, 2000, size=n)
    shares = np.round(rng.uniform(1.0, 60.0, size=n), 1)
    table = pd.DataFrame({
        "NAME": [f"Made-up tract {i}" for i in range(n)],
        "B91234_001E": counts,
        "B91234_001M": np.full(n, margin),
        "DP91_0001PE": shares,
        "DP91_0001PM": np.full(n, 4.5),
        "state": "99",
        "county": "001",
        "tract": [f"{i:06d}" for i in range(n)],
    })
    if text:
        for column in ("B91234_001E", "B91234_001M", "DP91_0001PE", "DP91_0001PM"):
            table[column] = table[column].astype(str)
    return table


def _zero_margins(table: pd.DataFrame) -> pd.DataFrame:
    zeroed = table.copy()
    for _estimate, margin in estimate_margin_pairs(list(table.columns)):
        zeroed[margin] = "0" if table[margin].dtype == object else 0
    return zeroed


def test_pairs_are_found_by_the_publishers_naming():
    columns = ["B91234_001E", "B91234_001M", "DP91_0001PE", "DP91_0001PM", "B91234_002E",
               "E_MADEUP", "M_MADEUP", "EP_MADEUP", "MP_MADEUP", "NAME", "GEO_ID"]

    assert estimate_margin_pairs(columns) == [
        ("B91234_001E", "B91234_001M"), ("DP91_0001PE", "DP91_0001PM"),
        ("EP_MADEUP", "MP_MADEUP"), ("E_MADEUP", "M_MADEUP"),
    ]


@pytest.mark.parametrize("text", [True, False])
def test_a_zero_margin_draw_returns_the_table_exactly(text):
    table = _zero_margins(_acs_table(text=text))

    drawn = perturb_estimates(table, seed=0, draw=3)

    assert drawn.equals(table)


def test_a_draw_moves_estimates_within_their_margins_and_keeps_their_type():
    table = _acs_table()

    drawn = perturb_estimates(table, seed=0, draw=1)

    assert drawn["B91234_001E"].map(type).eq(str).all(), "text stays text"
    assert not drawn["B91234_001E"].equals(table["B91234_001E"])
    counts = pd.to_numeric(drawn["B91234_001E"])
    assert (counts == counts.round()).all(), "a count stays a whole number"
    shares = drawn["DP91_0001PE"]
    assert shares.str.fullmatch(r"\d+\.\d").all(), "a percentage keeps its one decimal"


def test_the_spread_is_the_standard_error_the_90_percent_margin_implies():
    table = pd.DataFrame({"GEOID": ["a"], "B91234_001E": [100_000], "B91234_001M": [16_450]})

    values = [perturb_estimates(table, seed=7, draw=i)["B91234_001E"].iloc[0] for i in range(400)]

    assert np.std(values) == pytest.approx(10_000, rel=0.12)
    assert np.mean(values) == pytest.approx(100_000, rel=0.02)


def test_counts_are_clipped_at_zero_and_percentages_at_one_hundred():
    table = pd.DataFrame({
        "GEOID": ["a", "b"],
        "B91234_001E": [3, 4], "B91234_001M": [900, 900],
        "DP91_0001PE": [99.0, 98.0], "DP91_0001PM": [80.0, 80.0],
    })

    draws = [perturb_estimates(table, seed=1, draw=i) for i in range(50)]

    assert min(d["B91234_001E"].min() for d in draws) == 0
    assert max(d["DP91_0001PE"].max() for d in draws) == 100.0
    assert min(d["DP91_0001PE"].min() for d in draws) >= 0.0


def _share_table() -> pd.DataFrame:
    """Four tracts whose column holds a share near the top of its range, under a wide margin."""
    return pd.DataFrame({
        "GEOID": ["a", "b", "c", "d"],
        "B91234_002E": [95.0, 96.0, 97.0, 98.0],
        "B91234_002M": [80.0, 80.0, 80.0, 80.0],
    })


_SHARE_LABEL = {"B91234_002E": "Percent of made-up households"}


def test_an_estimate_labelled_as_a_percentage_never_exceeds_one_hundred():
    table = _share_table()

    labelled = [perturb_estimates(table, seed=1, draw=i, labels=_SHARE_LABEL) for i in range(60)]
    unlabelled = [perturb_estimates(table, seed=1, draw=i) for i in range(60)]

    assert max(d["B91234_002E"].max() for d in labelled) == 100.0, "it reaches the clip, not past"
    assert min(d["B91234_002E"].min() for d in labelled) >= 0.0
    assert max(d["B91234_002E"].max() for d in unlabelled) > 100.0, (
        "a percentage whose code does not say so, with no label, is clipped at zero only"
    )


@pytest.mark.parametrize("label, clipped", [
    ("Percent of made-up households", True),
    ("PERCENTAGE of made-up households", True),
    ("Share of made-up households (percent)", True),
    ("Percentile of made-up households", False),
    ("Count of made-up households", False),
])
def test_a_label_marks_a_percentage_by_the_whole_word_in_any_case(label, clipped):
    table = _share_table()

    drawn = [
        perturb_estimates(table, seed=1, draw=i, labels={"B91234_002E": label}) for i in range(60)
    ]

    assert bool(max(d["B91234_002E"].max() for d in drawn) <= 100.0) is clipped


def test_a_label_for_another_column_does_not_clip_this_one():
    table = _share_table()

    drawn = [
        perturb_estimates(table, seed=1, draw=i, labels={"B91234_009E": "Percent of anything"})
        for i in range(60)
    ]

    assert max(d["B91234_002E"].max() for d in drawn) > 100.0


def test_labels_reach_each_layers_draws_through_the_floor():
    table = _share_table()
    seen: list[float] = []

    def replay(frames):
        seen.append(float(frames["acs"]["B91234_002E"].max()))
        return ["a"]

    floor_from_layers(replay, {"acs": table}, ["a"], draws=40, seed=0,
                      labels={"acs": _SHARE_LABEL})
    assert max(seen) <= 100.0

    seen.clear()
    floor_from_layers(replay, {"acs": table}, ["a"], draws=40, seed=0)
    assert max(seen) > 100.0


def test_codes_missing_values_and_missing_margins_are_left_as_published():
    table = pd.DataFrame({
        "GEOID": ["a", "b", "c", "d", "e"],
        "B91234_001E": ["-666666666", "500", "500", None, "500"],
        "B91234_001M": ["40", "-555555555", None, "40", "40"],
    })

    drawn = perturb_estimates(table, seed=2, draw=5)

    assert drawn["B91234_001E"][:4].equals(table["B91234_001E"][:4])
    assert list(drawn["B91234_001E"][:3]) == ["-666666666", "500", "500"]
    assert pd.isna(drawn["B91234_001E"].iloc[3])
    assert drawn["B91234_001E"].iloc[4] != "500", "only the last row has an estimate and a margin"


def test_a_draw_does_not_depend_on_row_order():
    table = _acs_table()
    shuffled = table.sample(frac=1.0, random_state=0)

    a = perturb_estimates(table, seed=0, draw=2).set_index("tract")
    b = perturb_estimates(shuffled, seed=0, draw=2).set_index("tract").loc[a.index]

    assert a.equals(b)


# -- (c) the floor perturbs every staged layer with margins ----------------------------------


def _top_by_both(k: int = 8):
    """The delivered analysis, standing in: rank tracts by the SVI index plus the ACS count."""

    def replay(layers: dict[str, pd.DataFrame]) -> list[str]:
        svi = layers["svi"].set_index(layers["svi"]["FIPS"].str[-6:])["RPL_THEMES"]
        acs = layers["acs"]
        counts = pd.Series(pd.to_numeric(acs["B91234_001E"]).to_numpy(), index=acs["tract"])
        score = svi.rank(pct=True) + counts.reindex(svi.index).rank(pct=True)
        return list(score.sort_values(ascending=False, kind="mergesort").index[:k])

    return replay


def _layers(n: int = 30) -> dict[str, pd.DataFrame]:
    svi = _svi_layer(n)
    svi["FIPS"] = [f"99001{i:06d}" for i in range(n)]
    return {"svi": svi, "acs": _acs_table(n)}


def test_one_draw_perturbs_every_layer_and_the_floor_names_them():
    layers = _layers()
    replay = _top_by_both()

    detail = floor_from_layers(replay, layers, replay(layers), svi="svi", draws=40, seed=0)

    assert detail["layers_perturbed"] == ["acs", "svi"]
    assert detail["floor"] > 0.0
    assert "acs, svi" in detail["lower_bound_reason"]
    assert set(detail["validity_gate"]) == {"recipe_max_abs_diff", "ordering_spearman"}


def test_a_layer_the_analysis_ignores_leaves_the_svi_floor_exactly_as_it_was():
    layers = _layers()

    def by_index(frames):
        return list(frames["svi"].sort_values(["RPL_THEMES", "FIPS"], ascending=[False, True])
                    ["FIPS"].head(8))

    both = floor_from_layers(by_index, layers, by_index(layers), svi="svi", draws=30, seed=0)
    alone = floor_from_replays(lambda layer: by_index({"svi": layer}), layers["svi"],
                               by_index(layers), draws=30, seed=0)

    assert both["shifts"] == alone["shifts"]
    assert alone["layers_perturbed"] == ["svi"]


def test_an_acs_only_run_now_has_a_floor():
    layers = {"acs": _acs_table()}

    def by_count(frames):
        acs = frames["acs"]
        order = pd.to_numeric(acs["B91234_001E"]).sort_values(ascending=False, kind="mergesort")
        return list(acs.loc[order.index[:8], "tract"])

    detail = floor_from_layers(by_count, layers, by_count(layers), draws=30, seed=0)

    assert detail["layers_perturbed"] == ["acs"] and detail["floor"] > 0.0
    assert detail["validity_gate"] == {}


def test_the_validity_gate_applies_unchanged():
    layers = _layers()
    layers["svi"].loc[0, "SPL_THEMES"] += 1.0
    replay = _top_by_both()

    with pytest.raises(ValidityGateError, match="does not reproduce the published index"):
        floor_from_layers(replay, layers, replay(layers), svi="svi", draws=5, seed=0)

    with pytest.raises(ValidityGateError, match="delivered answer"):
        floor_from_layers(replay, _layers(), ["not", "delivered"], svi="svi", draws=5, seed=0)


# -- measure_run_floor on a workspace with both layers ---------------------------------------


def _workspace(tmp_path, *, with_svi: bool = True):
    layers = _layers()
    index = {}
    if with_svi:
        layers["svi"].to_parquet(tmp_path / "svi_made_up.parquet", index=False)
        index["svi_made_up"] = {"path": "svi_made_up.parquet", "format": "parquet",
                                "source": "cdc_svi_tract"}
    layers["acs"].to_parquet(tmp_path / "acs_made_up.parquet", index=False)
    index["acs_made_up"] = {"path": "acs_made_up.parquet", "format": "parquet",
                            "source": "census_acs"}
    pd.DataFrame({"GEOID": ["a"], "value": [1]}).to_parquet(tmp_path / "plain.parquet")
    index["plain"] = {"path": "plain.parquet", "format": "parquet", "source": "made_up"}
    (tmp_path / "result.csv").write_text("unit,score\nx,1\n")
    (tmp_path / "layers.json").write_text(json.dumps(index))
    return SimpleNamespace(directory=tmp_path)


def _replay_from_worker(sandbox, workspace, code, assignment, *, use_svi: bool = True):
    index = json.loads((workspace.directory / "layers.json").read_text())

    def read(name):
        path = index[name]["path"]
        return pd.read_parquet(path if path.startswith("/") else workspace.directory / path)

    layers = {"acs": read("acs_made_up")}
    if use_svi:
        layers["svi"] = read("svi_made_up")
        top = _top_by_both(5)(layers)
    else:
        acs = layers["acs"]
        order = pd.to_numeric(acs["B91234_001E"]).sort_values(ascending=False, kind="mergesort")
        top = list(acs.loc[order.index[:5], "tract"])
    return SimpleNamespace(ok=True, top_k=lambda k: top[:k])


def _sandbox(tmp_path):
    from beacon.sandbox import ExecutionSandbox

    return ExecutionSandbox(timeout=30, workdir=tmp_path)


def test_the_run_floor_perturbs_the_svi_and_acs_layers_and_puts_both_back(tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrate, "replay_once", _replay_from_worker)
    workspace = _workspace(tmp_path)
    files = ("svi_made_up.parquet", "acs_made_up.parquet", "plain.parquet", "result.csv")
    before = {name: (tmp_path / name).read_bytes() for name in files}
    delivered = _replay_from_worker(None, workspace, "", {}).top_k(5)
    manifest = Manifest(run_id="t", prompt="t")

    floor, detail, frame, resample = measure_run_floor(
        manifest, workspace=workspace, sandbox=_sandbox(tmp_path), code="", delivered=delivered,
        k=5, draws=20,
    )

    assert floor is not None and floor > 0.0
    assert detail["layers_perturbed"] == ["acs_made_up", "svi_made_up"]
    assert frame is not None and "RPL_THEMES" in frame and len(resample(0)) == 5
    assert any("perturbing acs_made_up, svi_made_up" in n for n in manifest.notes)
    assert {name: (tmp_path / name).read_bytes() for name in files} == before


def test_a_run_that_staged_only_acs_estimates_gets_a_floor(tmp_path, monkeypatch):
    def acs_only(*args, **kwargs):
        return _replay_from_worker(*args, **kwargs, use_svi=False)

    monkeypatch.setattr(orchestrate, "replay_once", acs_only)
    workspace = _workspace(tmp_path, with_svi=False)
    delivered = acs_only(None, workspace, "", {}).top_k(5)

    floor, detail, frame, _resample = measure_run_floor(
        Manifest(run_id="t", prompt="t"), workspace=workspace, sandbox=_sandbox(tmp_path),
        code="", delivered=delivered, k=5, draws=20,
    )

    assert floor is not None and detail["layers_perturbed"] == ["acs_made_up"]
    assert frame is None, "no SVI frame to hand to the equity measure"


# -- a layer whose margins are all missing or zero has nothing to resample -------------------


def _unusable_margins(table: pd.DataFrame) -> pd.DataFrame:
    """The same table with every margin either "0" or missing, so none can move an estimate."""
    out = table.copy()
    for _estimate, margin in estimate_margin_pairs(list(table.columns)):
        out[margin] = ["0" if i % 2 else None for i in range(len(out))]
    return out


def test_a_margin_is_usable_when_positive_beside_a_valid_estimate():
    table = pd.DataFrame({
        "GEOID": list("abcdef"),
        "B91234_001E": ["100", "-666666666", "50", None, "70", "80"],
        "B91234_001M": ["20", "30", "0", "10", "-555555555", None],
    })

    assert usable_margin_count(table) == 1, "only the first row has both halves"
    assert usable_margin_count(pd.DataFrame({"GEOID": ["a"], "B91234_001E": [5]})) == 0


def test_usable_margins_are_counted_in_both_publishers_namings():
    layer = _svi_layer()

    assert usable_margin_count(layer) == 239, "the -999 cell is not a valid estimate"
    assert usable_margin_count(_zeroed(layer)) == 0
    assert usable_margin_count(_unusable_margins(_acs_table())) == 0
    assert usable_margin_count(_acs_table()) == 60


def test_a_run_whose_layers_have_no_usable_margin_has_no_floor_and_says_why(tmp_path, monkeypatch):
    def acs_only(*args, **kwargs):
        return _replay_from_worker(*args, **kwargs, use_svi=False)

    monkeypatch.setattr(orchestrate, "replay_once", acs_only)
    workspace = _workspace(tmp_path, with_svi=False)
    _unusable_margins(_acs_table()).to_parquet(tmp_path / "acs_made_up.parquet", index=False)
    delivered = acs_only(None, workspace, "", {}).top_k(5)
    manifest = Manifest(run_id="t", prompt="t")

    floor, detail, frame, resample = measure_run_floor(
        manifest, workspace=workspace, sandbox=_sandbox(tmp_path), code="", delivered=delivered,
        k=5, draws=20,
    )

    reason = (
        "no staged layer publishes a usable margin of error (every margin is missing or zero)"
    )
    assert (floor, frame, resample) == (None, None, None)
    assert detail == {"floor": None, "reason": reason, "k": 5, "answer_kind": "ranking"}
    assert any(n == f"noise floor not measured: {reason}" for n in manifest.notes)


def test_an_acs_layer_without_a_usable_margin_is_left_out_of_the_perturbed_set(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(orchestrate, "replay_once", _replay_from_worker)
    workspace = _workspace(tmp_path)
    _unusable_margins(_acs_table()).to_parquet(tmp_path / "acs_made_up.parquet", index=False)
    files = ("svi_made_up.parquet", "acs_made_up.parquet", "result.csv")
    before = {name: (tmp_path / name).read_bytes() for name in files}
    delivered = _replay_from_worker(None, workspace, "", {}).top_k(5)

    floor, detail, frame, _resample = measure_run_floor(
        Manifest(run_id="t", prompt="t"), workspace=workspace, sandbox=_sandbox(tmp_path),
        code="", delivered=delivered, k=5, draws=20,
    )

    assert floor is not None and floor > 0.0
    assert detail["layers_perturbed"] == ["svi_made_up"]
    assert frame is not None and "RPL_THEMES" in frame
    assert {name: (tmp_path / name).read_bytes() for name in files} == before


def test_an_svi_layer_without_a_usable_margin_is_left_out_of_the_perturbed_set(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(orchestrate, "replay_once", _replay_from_worker)
    workspace = _workspace(tmp_path)
    _zeroed(_layers()["svi"]).to_parquet(tmp_path / "svi_made_up.parquet", index=False)
    delivered = _replay_from_worker(None, workspace, "", {}).top_k(5)

    floor, detail, frame, _resample = measure_run_floor(
        Manifest(run_id="t", prompt="t"), workspace=workspace, sandbox=_sandbox(tmp_path),
        code="", delivered=delivered, k=5, draws=20,
    )

    assert floor is not None and floor > 0.0
    assert detail["layers_perturbed"] == ["acs_made_up"]
    assert frame is None, "an SVI layer that did not move is not handed on as a resampled one"


# -- a staged layer that cannot be read ------------------------------------------------------


def _register_broken_layer(tmp_path) -> None:
    """Add a staged layer whose file is not parquet to the workspace's layer index."""
    (tmp_path / "broken.parquet").write_bytes(b"this is not a parquet file")
    index = json.loads((tmp_path / "layers.json").read_text())
    index["broken"] = {"path": "broken.parquet", "format": "parquet", "source": "made_up"}
    (tmp_path / "layers.json").write_text(json.dumps(index))


def _spy_on_restore(monkeypatch) -> list[bool]:
    restored: list[bool] = []
    real = orchestrate.restore_results

    def restore(workspace, state):
        restored.append(True)
        real(workspace, state)

    monkeypatch.setattr(orchestrate, "restore_results", restore)
    return restored


def test_an_unreadable_staged_layer_gives_no_floor_instead_of_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrate, "replay_once", _replay_from_worker)
    workspace = _workspace(tmp_path)
    _register_broken_layer(tmp_path)
    files = ("svi_made_up.parquet", "acs_made_up.parquet", "broken.parquet", "result.csv")
    before = {name: (tmp_path / name).read_bytes() for name in files}
    restored = _spy_on_restore(monkeypatch)
    manifest = Manifest(run_id="t", prompt="t")

    floor, detail, frame, resample = measure_run_floor(
        manifest, workspace=workspace, sandbox=_sandbox(tmp_path), code="", delivered=["a"],
        k=5, draws=10,
    )

    assert (floor, frame, resample) == (None, None, None)
    assert detail["floor"] is None and detail["k"] == 5 and detail["answer_kind"] == "ranking"
    assert detail["reason"].startswith("the staged layers could not be read: ")
    assert any(n.startswith("noise floor not measured: the staged layers") for n in manifest.notes)
    assert restored == [True], "the delivered files are put back on this path too"
    assert {name: (tmp_path / name).read_bytes() for name in files} == before


def test_a_layer_that_fails_to_load_is_reported_the_same_way(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path)
    restored = _spy_on_restore(monkeypatch)

    def refuse(path, fmt):
        raise OSError("the file went away")

    monkeypatch.setattr(orchestrate, "_read_layer", refuse)

    floor, detail, _frame, _resample = measure_run_floor(
        Manifest(run_id="t", prompt="t"), workspace=workspace, sandbox=_sandbox(tmp_path),
        code="", delivered=["a"], k=5, draws=10,
    )

    assert floor is None
    assert detail["reason"] == "the staged layers could not be read: OSError: the file went away"
    assert restored == [True]
