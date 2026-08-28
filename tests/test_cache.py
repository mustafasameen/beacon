"""What the fetch cache may and may not answer.

The cache exists in two roles and they are not the same promise. As a *fallback* it is reached
only after the live service has already failed, takes an entry of any age, and exists so that a
dead endpoint does not kill a run that has everything it needs on disk. As a *freshness window*
it is consulted before the network is touched at all, and that one has to be strict: every claim
this system makes about live federal data is false for anything it answers from disk without
saying so.

So the rules under test are: a young entry is served and the run says how young; an old one is
not; an entry with no recorded time is never young, whatever else it is; and with the window
shut the cache goes back to being what it was, which is a fallback and nothing else.
"""

from __future__ import annotations

import json
import time

import pytest
import requests

from beacon.manifest import Manifest
from beacon.sources import base
from beacon.sources.base import Payload, Source


class _Counted(Source):
    """A source that records how many times it actually reached for the network."""

    name = "counted_source"
    expects = "json"
    max_attempts = 1

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.reached = 0

    def build_request(self, **params):
        return ("https://example.invalid/service", {"where": "1=1"})

    def parse(self, body, **params):
        return Payload(data=body, source=self.name, url="u", body_type="json", n_records=7)

    def _validate(self, response, expected):
        return {"live": True}


@pytest.fixture
def reached(monkeypatch):
    """Count network attempts, and let a test decide whether they succeed."""
    calls = {"n": 0, "fail": False}

    def _get(*_a, **_k):
        calls["n"] += 1
        if calls["fail"]:
            raise requests.ConnectionError("service is down")

        class _R:
            status_code = 200

            def raise_for_status(self):
                return None

        return _R()

    monkeypatch.setattr(base.requests, "get", _get)
    return calls


def _seed(source, *, age_seconds: float | None) -> None:
    """Write a cache entry as a completed fetch would have, then age it."""
    url, query = source.build_request()
    source._write_cache(source.parse({"cached": True}), url, query)
    path = source._cache_path(url, query)
    raw = json.loads(path.read_text())
    if age_seconds is None:
        raw.pop("fetched_at", None)
    else:
        raw["fetched_at"] = time.time() - age_seconds
    path.write_text(json.dumps(raw))


def test_a_young_entry_is_served_without_asking_the_network(tmp_path, reached):
    source = _Counted(cache_dir=tmp_path, cache_max_age=3600)
    _seed(source, age_seconds=120)
    manifest = Manifest(run_id="t", prompt="p")

    payload = source.fetch(manifest)

    assert payload is not None and payload.from_cache
    assert reached["n"] == 0, "the network was not asked"
    record = manifest.fetches[-1]
    assert record.ok and record.from_cache
    assert record.attempts == 0, "no attempt was made, and the record says so"
    assert 115 <= (record.cache_age_seconds or 0) <= 125, "the age of what was served is recorded"
    assert any("was not asked" in n for n in manifest.notes), "and the run says it on the record"


def test_an_entry_past_the_window_goes_to_the_network(tmp_path, reached):
    source = _Counted(cache_dir=tmp_path, cache_max_age=3600)
    _seed(source, age_seconds=7200)
    manifest = Manifest(run_id="t", prompt="p")

    payload = source.fetch(manifest)

    assert reached["n"] == 1, "too old to serve, so the service was asked"
    assert payload is not None and not payload.from_cache
    assert payload.data == {"live": True}


def test_an_entry_with_no_recorded_time_is_never_fresh(tmp_path, reached):
    """Entries written before the fetch time was stored are still good fallbacks, not fresh ones."""
    source = _Counted(cache_dir=tmp_path, cache_max_age=86400)
    _seed(source, age_seconds=None)
    manifest = Manifest(run_id="t", prompt="p")

    source.fetch(manifest)

    assert reached["n"] == 1, "an entry that cannot prove its age does not pre-empt the network"


def test_with_the_window_shut_the_cache_is_still_a_fallback(tmp_path, reached):
    """Zero is the measurement setting: never serve ahead of the network, but never lose a run."""
    source = _Counted(cache_dir=tmp_path, cache_max_age=0)
    _seed(source, age_seconds=5)
    manifest = Manifest(run_id="t", prompt="p")

    reached["fail"] = True
    payload = source.fetch(manifest)

    assert reached["n"] == 1, "the network was asked first even though a fresh entry existed"
    assert payload is not None and payload.from_cache, "and the failure fell back to it"
    record = manifest.fetches[-1]
    assert record.from_cache and record.error, "recorded as a recovery, with what went wrong"
    assert any("does not reflect live data" in n for n in manifest.notes)


def test_the_liveness_probe_is_never_served_from_disk():
    """``beacon check`` answers "is the service up". A cached answer is a different question."""
    import inspect

    from beacon import probe

    source_text = inspect.getsource(probe)
    assert "cache_dir" not in source_text, (
        "the probe must construct its sources with no cache; a green tick served from disk "
        "says a dead endpoint is alive"
    )


def test_a_live_feed_is_never_cached(tmp_path, reached):
    """Some sources answer "what is happening now". Yesterday's copy is wrong, not cheap."""

    class _Live(_Counted):
        name = "live_feed"
        cacheable = False

    source = _Live(cache_dir=tmp_path, cache_max_age=86400)
    _seed_ok = source._cache_path(*source.build_request())
    assert _seed_ok is None, "a non-cacheable source has no cache path, so it neither reads nor writes"

    manifest = Manifest(run_id="t", prompt="p")
    source.fetch(manifest)
    source.fetch(manifest)

    assert reached["n"] == 2, "every call went to the service"
    assert not any(f.from_cache for f in manifest.fetches)


def test_every_registered_source_has_a_stable_cache_key():
    """A request carrying a timestamp keys a new cache entry per call: all writes, no hits.

    Caught in review rather than by a test: the earthquake catalogue builds its window from the
    current time to microsecond precision, so with caching on it would have written one entry
    per fetch and hit none of them. Sources like that declare themselves uncacheable; this makes
    the next one fail here instead of quietly filling a directory.
    """
    import time as _time

    import beacon.sources  # noqa: F401  (registers every source)
    from beacon.sources.registry import registered

    unstable = []
    for name, cls in sorted(registered().items()):
        if not getattr(cls, "cacheable", True):
            continue
        try:
            source = cls()
            first = source.build_request(**cls.probe_params)
            _time.sleep(0.002)
            second = source.build_request(**cls.probe_params)
        except Exception:
            continue  # construction needs a credential this test does not have; not our subject
        if first != second:
            unstable.append(name)

    assert not unstable, (
        f"these sources are marked cacheable but build a different request each call: "
        f"{unstable}. Either pin the varying parameter or set cacheable = False."
    )
