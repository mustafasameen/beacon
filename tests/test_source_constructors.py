"""Every registered source can be built the way the fetch tool builds it.

The fetch tool constructs each source with ``cache_dir`` and ``cache_max_age``. A source whose
constructor did not accept ``cache_max_age`` raised ``TypeError`` on every fetch, which the agent
saw only as a failed call (census_acs, until this test).
"""

import pytest

import beacon.sources  # noqa: F401  (registers every source)
from beacon.sources import registry


@pytest.mark.parametrize("name", sorted(registry.registered()))
def test_fetch_tool_can_construct(name, tmp_path, monkeypatch):
    monkeypatch.setenv("CENSUS_API_KEY", "test-key")
    source = registry.get(name)(cache_dir=tmp_path, cache_max_age=3600.0)
    assert source.name == name
