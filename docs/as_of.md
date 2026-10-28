# As-of mode

The benchmark poses past county events as requests answerable from data published before the event. A request can carry an `as_of` date. The storm source hides every record dated on or after it; the fire-perimeter source cannot be made safe by a date filter and is refused; three sources serve the data release that was public before it ([vintages.md](vintages.md)).

```json
[{"id": "storm-1", "prompt": "…", "domain": "hurricane", "as_of": "2024-09-20"}]
```

`as_of` is optional and is an ISO calendar date (`YYYY-MM-DD`); `load_requests` refuses anything else before a run starts. The prompt the agent receives is not changed. With no `as_of`, or `"as_of": null`, nothing below runs and the run records nothing about it.

## What is filtered

| Source | Date read (first one that parses) | Kept when |
|---|---|---|
| `nhc_active_storms` | `lastUpdate`, then `publicAdvisory.issuance` | the storm's latest advisory was issued before the cutoff |

`nifc_wfigs_fire_perimeters` is not filtered but **refused** in as-of mode (next section).

- **Strictly before.** The cutoff is 00:00 UTC on the `as_of` day. A record at 23:59:59 the day before is kept; one at exactly 00:00 on the day is removed. A date with no time is read as 00:00 UTC, and a time with no zone as UTC. ArcGIS epoch milliseconds, epoch seconds and ISO 8601 text all parse.
- **No usable date, no record.** A record whose date fields are all missing or unreadable cannot be shown to predate the cutoff, so it is removed and counted apart from the late ones. Without an `as_of`, undated records are returned as before.
- **Cache.** A filtered payload is never cached. (The storm source is already uncached, since it is a live feed.)

## Refused: fire perimeters

`nifc_wfigs_fire_perimeters` raises in a run with an `as_of` date, records the refusal on the manifest as a failed fetch, and asks the service nothing. It used to be filtered by `attr_FireDiscoveryDateTime`, then `poly_CreateDate`, but the service holds only the *current* perimeter of each fire: a fire discovered before the date comes back with the perimeter, acreage and containment it has now, which can describe the fire after the date. Hiding the later fires does not make the earlier ones' perimeters earlier. A run with no date is unchanged. See [vintages.md](vintages.md).

## Where the run says so

Each filtered storm fetch adds a note to the manifest (`<source>: as-of filter applied (as_of …): kept K of N records, removed R (L dated on or after it, U with no usable date)`) and an entry to `manifest.as_of_filters` with the same counts and the fields read. The date and the entries are in `manifest-*.json`, `batch_run.json`, `batch_spec.json` (the date), the batch log line (the date) and the transcript's `run` event. The fetch record's `n_records` is what the agent was given. The agent's tools do not return the removed counts: telling it how many storms it was not shown would tell it that there were some.

## What is not filtered, and why

| Source | Why it is unchanged |
|---|---|
| `cdc_svi_tract` | Not filtered by record date, but versioned: a run dated before SVI 2022's release (May 2024) is served SVI 2020 (from 2022-12-23; earlier dates are refused). See [vintages.md](vintages.md). |
| `census_acs` | Not filtered by record date, but versioned: the default `year` is the latest 5-year release public before the date (from 2022-12-09), a later year is refused, and `dataset` and `year` are checked exactly. See [vintages.md](vintages.md). |
| `fema_nri_tract` | Holds no record of any one event (modelled annual expected loss; its long-run averages can include earlier events, which this does not model). Versioned: a run dated on or before 2025-12-20 (v1.20.0 verified available by then; first publication date not established) is served v1.19.0 (March 2023) from a local archive. See [vintages.md](vintages.md). |
| `fema_nfhl_flood_zones` | Effective regulatory flood zones, not the extent of a flood. Served current: FEMA keeps no archive of past states. In as-of mode the manifest records, as a diagnostic the agent is not told, how many FIRM panels in the request have an effective date on or after the as-of date ([vintages.md](vintages.md)). |
| `fema_critical_facilities` | A snapshot of facility points. |
| `cms_hospitals` | The current provider list. It has no event records, but a facility the event closed would be missing from a later list. |
| `tigerweb_census_tracts`, `tigerweb_roads` | Boundaries and roads. |
| `usgs_3dep_elevation`, `usgs_3dep_elevation_raster` | Terrain. |
| `usgs_earthquake_catalog` | **Not safe in general, only out of scope.** It is queried for a time window the call sets (default the last 24 hours), and it does hold events by date, so a request about an earthquake would see it. The benchmark's events are storms; if an earthquake request is added, this source needs the same filter. |

## Limits to know

- The storm source is a *current* feed (active storms now). Under a past `as_of` it returns few records, often none: it holds no archive. A request that needs the storm itself has to be answered from data published before it, which this feed mostly does not hold.
- The filter reads one date per record and leaves the record's content as it is. A storm whose latest advisory predates the cutoff comes back with that advisory, not a later one.
- Batch runs only: `beacon run` and the chat interface have no `as_of` option. Any caller can set `Manifest.as_of` and every source that filters reads it from there at the start of each fetch.
