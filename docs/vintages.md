# Data vintages in as-of mode

A request can carry an `as_of` date ([as_of.md](as_of.md)). Storms are records, filtered by their own dates; fire perimeters are refused (below). Three other sources are *releases*: FEMA's National Risk Index, CDC/ATSDR's Social Vulnerability Index and the Census Bureau's 5-year American Community Survey are republished every year or two, and the live service always holds the newest. A run about September 2024 must be given the release a person could have opened in September 2024. With an `as_of` date these three sources serve that release; without one, nothing here runs and each source serves its newest release exactly as before.

## The releases and the rule

Each release records two dates (`Release` in `src/beacon/sources/vintages.py`). **Verified available by** is the earliest date by which the release was shown to be available (an archived agency page, a dated download); it is always known. **Published** is the agency's own publication date, recorded where it is known and credible. **The rule uses the later of the two**, so a release is never served to a date before it was verifiably available, and never before its stated publication date either.

| Source | Release | Verified available by | Published | Source of the dates |
|---|---|---|---|---|
| `fema_nri_tract` | v1.19.0 (March 2023) | 2023-03-23 | 2023-03-23 | FEMA, *National Risk Index Data Version and Update Documentation* (September 2025) |
| `fema_nri_tract` | v1.20.0 | 2025-12-20 | not established | FEMA's National Risk Index page as captured by the Internet Archive: absent 2025-11-20, announced 2025-12-20 ("December 2025 v1.20 National Risk Index Data Now Available"). The version document's "June 25, 2025" is contradicted by this and not used |
| `cdc_svi_tract` | SVI 2020 | 2022-12-22 | not established | CDC SVI 2020 documentation dated 2022-08-05 (the documentation's date, not the data's) and a state-hosted copy of the data published 2022-12-22 |
| `cdc_svi_tract` | SVI 2022 | 2024-05-31 | "May 2024", no day | ATSDR, SVI news page; held as the last day of the month, so it is never served early |
| `census_acs` | 2017-2021 5-year (year 2021) | 2022-12-08 | 2022-12-08 | census.gov, 2021 data release page: "2017-2021 ACS 5-year Estimates Released December 8" |
| `census_acs` | 2018-2022 5-year (year 2022) | 2023-12-07 | 2023-12-07 | census.gov, 2022 data release page |
| `census_acs` | 2019-2023 5-year (year 2023) | 2024-12-12 | 2024-12-12 | census.gov, 2023 data release page |
| `census_acs` | 2020-2024 5-year (year 2024) | 2026-01-29 | 2026-01-29 | census.gov, 2024 data release page |

The v1.20.0 date, in words: **verified available by 2025-12-20** (FEMA's NRI page as archived: absent 2025-11-20, announced 2025-12-20); **first publication date not established**. The same holds for SVI 2020: verified available by 2022-12-22, first publication date not established.

**One convention: a release is served when its rule date is strictly before the as-of date**, the same convention as the record filters in `as_of.md` (a release made available on the as-of day itself is not something the question could have been answered from). The table reaches back to the benchmark's earliest as-of date, 2023-03-24, for every source. So:

- NRI: `as_of` 2023-03-24 to 2025-12-20 gets v1.19.0 from the archive; 2025-12-21 and later gets the live layer (v1.20.0). `as_of` 2023-03-23 or earlier is refused, since nothing older than v1.19.0 is held and it was not yet public.
- SVI: from 2022-12-23 to 2024-05-31 gets SVI 2020; 2024-06-01 and later gets SVI 2022 from the live layer as before. `as_of` 2022-12-22 or earlier is refused.
- ACS: the default `year` is the latest year released strictly before `as_of`: 2021 from 2022-12-09, 2022 from 2023-12-08, 2023 from 2024-12-13, 2024 from 2026-01-30. A request for a later year than that raises an error naming the latest allowed year and its release date. `as_of` on or before 2022-12-08 is refused. An earlier year than the default is served (the survey publishes every December, so an earlier year was public before any date held here).
- **ACS dataset and year are checked exactly, always.** `dataset` must be exactly one of `acs/acs5`, `acs/acs5/subject`, `acs/acs5/profile`, `acs/acs5/cprofile` (compared as strings; nothing is built from a prefix), and `year` must be four ASCII digits. Anything else, including a path with `..`, `//`, a leading or trailing slash, an embedded year, a query or a fragment, is refused before any request, with or without an as-of date. The URL that is sent is built from the two checked values and parsed back: it must be `https://api.census.gov/data/<year>/<dataset>` and nothing else. (A prefix test once let `acs/acs5/../../../2024/acs/acs5` with `as_of` 2024-09-01 and `year` 2022 reach the 2024 release.)

The table and rules are in `src/beacon/sources/vintages.py` (`release_for(source_name, as_of)` returns the release as a dict, with both dates and its citation).

## What is not versioned

These are current layers. They have no archive of past states, so an `as_of` date does not change them.

| Source | Why |
|---|---|
| `fema_nfhl_flood_zones` | The effective regulatory flood zones as they stand. FEMA publishes no archive of past states of the NFHL, so a past date cannot be served; it is served current, with a diagnostic on the manifest (below). |
| `tigerweb_census_tracts`, `tigerweb_roads` | Current boundaries and roads. |
| `fema_critical_facilities`, `cms_hospitals` | Snapshots of facility lists. |
| `usgs_3dep_elevation`, `usgs_3dep_elevation_raster` | Terrain. |

(`usgs_earthquake_catalog` is covered in `as_of.md`.)

## Refused in as-of mode: fire perimeters

`nifc_wfigs_fire_perimeters` raises in a run with an `as_of` date, records the refusal on the manifest as a failed fetch of that source, and asks the service nothing. The service holds only the current perimeter of each fire. A fire discovered before the date comes back with the perimeter, acreage and containment it has now, which can describe the fire after the date; a filter on the discovery date (the earlier behaviour) hides later fires but cannot make a perimeter one that existed before the date. A run with no date is unchanged.

## NFHL: served current, with an effective-date diagnostic

`fema_nfhl_flood_zones` is served as currently effective. In as-of mode the fetch also counts, on the manifest only, how much of what was returned may postdate the date. The zone layer (28, "Flood Hazard Zones") has no effective-date field (its fields include `DFIRM_ID`, `VERSION_ID`, `FLD_ZONE`, `SOURCE_CIT`, none a date). The FIRM panel layer (3, "FIRM Panels") has `EFF_DATE` (and `PRE_DATE`), so the diagnostic asks layer 3 for the panels intersecting the request (its bounding box, or the box of the zones returned when the request had none) and counts those whose `EFF_DATE` is on or after the as-of date, and those with none. One note per request: `fema_nfhl_flood_zones: as-of diagnostic (box …, as_of …): … K of N FIRM panels intersecting the request have an effective date on or after … (U with no effective date) … Z zone polygons were returned. Recorded here only; the agent was not told`. The payload is exactly what the service sent. The panel layer is reached through an unregistered, optional helper (`fema_nfhl_firm_panels`); if it cannot be reached the note says the diagnostic could not be taken and the fetch still succeeds. It counts panels, not zones: a zone cannot be dated individually, and a panel effective after the date means the zones in it may differ from those in force at the date.

## National Risk Index v1.19.0, from a local archive

The live service holds only the newest version, so v1.19.0 is read from FEMA's own download. `fema_nri_tract` never calls the live service for a run dated on or before 2025-12-20.

**The file.** Set `BEACON_NRI_ARCHIVE_V119` to the path of `NRI_Table_CensusTracts.zip`. The copy used here is FEMA's official download as archived by the Internet Archive (`data/nri_archive/v1.19.0_wayback_20240607/`): 625,464,290 bytes, SHA-1 `3438abd76c7f1d9912d6e01fbc23cdee562a0380` (base32 `GQ4KXV3MP4OZSEWW4AP3YI6N5ZLCUA4A`, the Internet Archive's digest form). It holds `NRI_Table_CensusTracts.csv` (85,154 tracts by 467 columns, no geometry, stored uncompressed), `NRIDataDictionary.csv`, `NRI_HazardInfo.csv` and the March 2023 metadata. Unset variable, or a path that is not a file: the fetch fails with an `AcquisitionError` that says so and that the live service is deliberately not used instead. The failure is recorded on the manifest as a failed fetch of a required source.

**Refusals.** On load the table's `NRI_VER` column must say "March 2023" on every row and the data dictionary must say version 1.19.0; a zip that does not (another version, one stray row, no table, no dictionary, not a zip) is refused with the reason.

**Load once, read what is needed.** The first fetch of a process hashes the file and indexes each row's byte span and its four identifier columns (about one second for the real file); later fetches of the same path and SHA-1 reuse the index. A fetch parses only the rows it returns.

**Queries.** The supported `where` forms are the ones agents write: `STCOFIPS='12057'`, `STATEFIPS='12'`, `COUNTYFIPS='057'` (joined by `AND`), `TRACTFIPS='…'`, `TRACTFIPS IN (…)`, `TRACTFIPS LIKE 'prefix%'` and `1=1`. Anything else (an `OR`, a condition on a score) is an error that lists these. `out_fields`, `count_only`, `offset` and `page_size` work as on the live layer, including the refusal of an unpaged response over 2,000 rows. `bbox` is refused: the table has no geometry to intersect.

**The payload** is the live source's: a GeoJSON FeatureCollection in EPSG:4326, one feature per tract in `TRACTFIPS` order, properties typed from the data dictionary (integers, doubles, text; an empty cell is `None`), `has_more` for paging. The table's row id `OID_` is exposed as `OBJECTID`, the live layer's name. The live layer also has `Shape__Area` and `Shape__Length`, which the table does not.

**Geometry.** The live layer carries tract polygons; the table does not. With `return_geometry` true (the default, as on the live layer) the polygons are the 2020 Census tract polygons from the Census Bureau's TIGERweb `Census2020` service (`…/tigerWMS_Census2020/MapServer/6`), joined on the tract GEOID. v1.19.0 is a 2020-tract release (85,154 tracts; Harris County has 1,115; Hillsborough County, FL has 333 and all 333 find a polygon), and TIGERweb's January 2020 vintage is fixed, so it cannot carry a later boundary. Requests go in chunks of 150 GEOIDs, are recorded on the manifest as fetches of `tigerweb_census_tracts_2020` (an unregistered helper, so the roster of sources is unchanged), and use the same cache as other fetches. If TIGERweb cannot be reached the NRI fetch fails with a message saying to retry or pass `return_geometry=false`; with `return_geometry=false` the archive alone is read and no network call is made. A tract the polygon layer lacks has null geometry and a note says how many.

**What the manifest records.** One note per run (not per page): the version served and its `NRI_VER`, its public date, the archive's file name, SHA-1 (hex and base32), that the live service was not called, and where the geometry came from (or that none was returned). Each fetch is also a `Fetch` with `attempts: 0` and a `file://` url.

**Why v1.20.0 is dated 2025-12-20.** FEMA's version documentation says v1.20.0 was "publicly released on June 25, 2025", under the heading "Data Version v1.20.0 (December 2025)". FEMA's own National Risk Index page does not bear that out: the Internet Archive's capture of 2025-11-20 announces no v1.20, and the capture of 2025-12-20 reads "December 2025 v1.20 National Risk Index Data Now Available". The live layer reports `NRI_VER` "December 2025" and was last edited 2025-12-16; OpenFEMA's v1.20 tract zip is dated 2025-12-18. The latest of these dates, 2025-12-20, is held as the verified-available date and the rule uses it; the first publication date is not established, so v1.20.0 is never served to a date before it was verifiably available.

## SVI 2020, from CDC's consolidated layer

SVI 2022 was released in May 2024. For a run dated 2022-12-23 to 2024-05-31 `cdc_svi_tract` serves SVI 2020; a run dated 2022-12-22 or earlier is refused (SVI 2020 was verified available by 2022-12-22, and its first publication date is not established).

**Where it lives.** The CDC server that hosts the 2022 layer (`onemap.cdc.gov/onemapservices/rest/services/SVI`) has SVI 2000, 2010, 2014 and 2022 as separate MapServers, and no separate SVI 2020 tract service. The one CDC service there with 2020 tracts is `SVI_consolidated_data/MapServer/0`, a single layer holding every release year (2000, 2010, 2014, 2016, 2018, 2020, 2022) at county, tract and ZCTA level, nationally and state-ranked. It does not use the standard field names (`STCNTY`, `RPL_THEMES`, `EPL_POV150`): it has `FIPS`, `Overall_SVI_Percentile`, `Theme1_EPL_POV150`. Queries select `ReleaseYear=2020 AND GeoLevel='tract' AND Comparison='national'` (county Hillsborough, FL: 333 tracts, the same count as the 2022 layer).

**The mapping.** The agent's queries, the noise floor's SVI recipe (`EPL_`, `SPL_THEMES`, `RPL_THEMES`) and the validity gate all use the standard names, so the source translates in both directions: the `where` clause and `out_fields` going out (`STCNTY='12057'` becomes `FIPS LIKE '12057%'`; `RPL_THEMES >= 0.9` becomes `Overall_SVI_Percentile >= 0.9`), and each feature's properties coming back (155 standard names, in the standard order). `STCNTY`, `STATE` and `ST_ABBR` are computed from `FIPS`. `COUNTY`, `LOCATION` and `AREA_SQMI` are not in the consolidated layer and are not returned: a `where` on them is refused, and a request for them in `out_fields` is dropped with a note. Missing values stay `-999`, as CDC publishes them.

**Checked.** The same mapping applied to the consolidated layer's *2022* rows reproduces CDC's standard 2022 service for Hillsborough County, FL: 150 value fields by 333 tracts, 49,950 values compared, and the 278 that differ are all `MP_CROWD`, the margin of error of the crowding percentage (the consolidated value is smaller on each of them, by 0.1 to 34.4 percentage points; `E_CROWD` and `EP_CROWD` agree). The 2020 rows are a different publication of the same kind, and `MP_CROWD` is the one column to treat with caution. On the 2020 rows for the same county, `check_published_index` (the noise floor's gate) passes: `sum(EPL_)` reproduces `SPL_THEMES` to 4e-15 and the rank agrees with `RPL_THEMES` at Spearman 0.99999983. Tests: `test_live_the_svi_name_mapping_reproduces_the_standard_2022_layer` and `test_live_svi_2020_for_hillsborough_with_the_cutoff_may_2024`.

**Not known.** The layer does not label the survey years behind the 2020 estimates, so none is stated.

## ACS

`census_acs` takes its year from the date as above and records the year served on the manifest (`census_acs: as-of release served (as_of …): ACS 5-year year 2022, the default for this date; …`). A refused year, dataset or date is recorded as a failed fetch and raised (a `VintageError` for a date or a year the date does not allow, an `AcquisitionError` for a malformed year or a dataset outside the four allowed paths) before any request is made.

## What the agent is told about the source

`describe_source` and `list_sources` read a source's class: its one-line `description`, its docstring and its `PARAMETERS`. Those describe the newest release (the NRI docstring names v1.20.0, "December 2025" and the `IFLD_` flooding fields), so for a run served an older one they are wrong. `vintages.describe_for(source_name, as_of)` returns the text for the release actually served, or `None` when the class text is right:

- NRI: names v1.19.0 and March 2023, uses `RFLD_` for riverine flooding, mentions no v1.20 field, and carries the field documentation from FEMA's `NRIDataDictionary.csv` for this version (the 41 non-hazard fields with FEMA's alias and type, the 26 per-hazard suffixes, and which hazards lack which). A test (`test_live_nri_v1_19_0_for_hillsborough_from_the_real_archive`) checks that the documented columns are exactly the real table's 467.
- SVI: names the 2020 release, the standard names, the fields not provided and the `MP_CROWD` caution.
- ACS: the `year` default and ceiling for the date, and the four allowed dataset paths.

**Integration (made on e8-arms after the merge).** `make_list_sources_tool(manifest)` and `make_describe_source_tool(manifest)` call `describe_for` with the run's as-of date; `tests/test_release_text.py`. Before that: `describe_source` and `list_sources` (`make_describe_source_tool`, `make_list_sources_tool` in `agent/tools.py`) build their text from the class alone and have no handle on the run's as-of date, and the files that build the tools (`agent/tools.py`, `agent/analyst.py`) were outside this change. Until they call the function above, an agent in as-of mode that asks `describe_source` for these three sources reads the newest release's text, while the data it fetches are the older release (and `inspect` shows the real columns). The change is small: pass the run's manifest to the two tool builders and, in the handler,

```python
override = vintages.describe_for(name, parse_as_of(manifest.as_of))
if override:
    result["description"] = override["handbook"]               # describe_source
    result["parameters"] = override.get("parameters", result["parameters"])
    # list_sources: override["description"] in place of the class description
```

## Running the live checks

Not in the default suite. `BEACON_RUN_NETWORK_TESTS=1 BEACON_NRI_ARCHIVE_V119=<path to the zip> pytest tests/test_vintages.py -k test_live`: the NRI archive for Hillsborough County (333 tracts, version column, EAL components, columns equal to the documented ones, 333 of 333 polygons from TIGERweb and no request to FEMA), SVI 2020 for the same county with `as_of` 2024-05-15, and the mapping check above. The NFHL diagnostic has a live check of its own (`test_live_nfhl_effective_date_diagnostic_for_a_harris_county_box`).
