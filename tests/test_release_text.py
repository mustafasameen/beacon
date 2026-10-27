"""describe_source and list_sources name the data release a run with an as-of date is served."""

from beacon.agent.tools import make_describe_source_tool, make_list_sources_tool
from beacon.manifest import Manifest

NRI, SVI, ACS = "fema_nri_tract", "cdc_svi_tract", "census_acs"


def _describe(manifest, name):
    return make_describe_source_tool(manifest).handler({"name": name})


def test_without_an_as_of_date_the_text_is_the_class_text():
    plain = _describe(None, NRI)
    dated_none = _describe(Manifest(prompt="p"), NRI)

    assert plain == dated_none
    assert "IFLD" in plain["description"]
    assert make_list_sources_tool(None).handler({}) == make_list_sources_tool(Manifest(prompt="p")).handler({})


def test_a_2024_run_is_told_about_nri_v1_19_and_svi_2020():
    manifest = Manifest(prompt="p", as_of="2024-05-15")

    nri = _describe(manifest, NRI)
    svi = _describe(manifest, SVI)
    listed = make_list_sources_tool(manifest).handler({})

    assert "1.19.0" in nri["description"] and "RFLD_" in nri["description"]
    assert "IFLD" not in nri["description"]
    assert "2020" in svi["description"]
    assert "1.19.0" in listed[NRI] and "2020" in listed[SVI]


def test_a_run_after_v1_20_is_public_gets_the_class_text_for_nri():
    manifest = Manifest(prompt="p", as_of="2026-03-01")

    assert _describe(manifest, NRI) == _describe(None, NRI)
