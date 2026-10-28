"""American Community Survey demographic estimates from the Census Bureau's ACS API.

The ACS is the Census Bureau's continuously updated survey of population and housing
characteristics the decennial census does not ask about every ten years: income, poverty,
disability, vehicle access, language spoken at home, and the other variables that most
vulnerability and exposure indices, including this package's SVI source, are themselves built
from. Pulling ACS directly, rather than relying only on a pre-built index like SVI, is what lets
a pipeline ask a different question than the one SVI's fixed sixteen variables already answer.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, ClassVar, Sequence
from urllib.parse import urlsplit

import requests

from beacon.errors import AcquisitionError
from beacon.manifest import Manifest
from beacon.sources import vintages
from beacon.sources.base import Payload, Source
from beacon.sources.registry import register

DEFAULT_YEAR = 2022
DEFAULT_DATASET = "acs/acs5"
#: The only dataset paths this source will request, compared exactly. All four are the 5-year
#: survey, the one that publishes tracts. A path is never built from anything else: a prefix test
#: let ``acs/acs5/../../../2024/acs/acs5`` climb out of the dataset into another year's release.
ALLOWED_DATASETS = ("acs/acs5", "acs/acs5/subject", "acs/acs5/profile", "acs/acs5/cprofile")
_YEAR = re.compile(r"[0-9]{4}")
_API = "https://api.census.gov/data"


def check_year(year: Any) -> str:
    """``year`` as four ASCII digits, or an :class:`AcquisitionError`.

    An integer or a string of exactly four digits; nothing else (no sign, space, path or query).
    """
    if isinstance(year, bool) or not isinstance(year, (int, str)):
        raise AcquisitionError(f"census_acs: year {year!r} is not a four-digit ACS release year")
    text = str(year)
    if not _YEAR.fullmatch(text):
        raise AcquisitionError(f"census_acs: year {year!r} is not a four-digit ACS release year")
    return text


def check_dataset(dataset: Any) -> str:
    """``dataset`` if it is exactly one of :data:`ALLOWED_DATASETS`, else an error naming them."""
    if not isinstance(dataset, str) or dataset not in ALLOWED_DATASETS:
        raise AcquisitionError(
            f"census_acs: dataset {dataset!r} is not accepted. The dataset must be exactly one of "
            f"{', '.join(ALLOWED_DATASETS)}; no other path is requested."
        )
    return dataset


def acs_url(year: Any, dataset: Any) -> str:
    """``https://api.census.gov/data/<year>/<dataset>`` for an allowed year and dataset only.

    The URL is built from the two checked values and then parsed back: it must be the Census
    API's host, with exactly the path ``/data/<year>/<dataset>``, no dot segment, empty segment,
    query or fragment. Anything else raises, whatever the inputs were.
    """
    text, path = check_year(year), check_dataset(dataset)
    url = f"{_API}/{text}/{path}"
    parts = urlsplit(url)
    segments = parts.path.split("/")
    sound = (
        parts.scheme == "https"
        and parts.netloc == "api.census.gov"
        and parts.path == f"/data/{text}/{path}"
        and not parts.query
        and not parts.fragment
        and all(segments[1:])
        and not {".", ".."} & set(segments)
    )
    if not sound:
        raise AcquisitionError(f"census_acs: refusing to request {url!r}")
    return url
#: NAME is the human-readable geography label the API always accepts; B01003_001E is total
#: population, present in every ACS release, which makes it a safe default when a caller has not
#: said which variables they actually want.
DEFAULT_VARIABLES = ("NAME", "B01003_001E")

#: The most variables the ACS API answers in one request.
MAX_VARIABLES = 50

#: An estimate code and the stem its margin shares: B01003_001E and B01003_001M, S1701_C01_001E
#: and S1701_C01_001M, DP05_0001PE (a percentage) and DP05_0001PM.
_ESTIMATE = re.compile(r"^(?P<stem>[A-Z][A-Z0-9]*(?:_C\d+)?_\d+)(?P<suffix>P?E)$")


def acs_margin_of(code: str) -> str | None:
    """The code of an ACS estimate's margin of error, or ``None`` for a code that is not one."""
    match = _ESTIMATE.match(code)
    if match is None:
        return None
    return match["stem"] + ("PM" if match["suffix"] == "PE" else "M")


def _unknown_variables(error: str | None) -> list[str] | None:
    """The variables an error says the API does not know, or ``None`` if it says no such thing.

    The API answers an unknown variable with HTTP 400 and a body such as
    ``error: unknown variable 'B01003_001M'``. The list is empty when the error says a variable
    is unknown without naming it.
    """
    if not error or "unknown variable" not in error.lower():
        return None
    named = re.findall(r"unknown variable\W+([A-Za-z][A-Za-z0-9_]*)", error, flags=re.IGNORECASE)
    return [code.upper() for code in named]


def with_margins(variables: Sequence[str]) -> list[str]:
    """The requested codes, each estimate followed by its margin, within the API's limit.

    A margin already asked for is not asked for twice. When the limit is reached the remaining
    margins are left out of the request, and :meth:`AmericanCommunitySurvey.parse` records them
    as missing rather than letting the estimate look as if it had none.
    """
    requested = list(variables)
    out = list(requested)
    for code in requested:
        margin = acs_margin_of(code)
        if margin is None or margin in out or len(out) >= MAX_VARIABLES:
            continue
        out.insert(out.index(code) + 1, margin)
    return out


@register
class AmericanCommunitySurvey(Source):
    """ACS 5-year estimates, tract level, for a given state and, optionally, county.

    Requires a Census API key, read from the ``CENSUS_API_KEY`` environment variable at
    construction time rather than at fetch time. A keyless request to ``api.census.gov`` does not
    fail loudly: it answers with HTTP 200 and an HTML page titled "Missing Key", a few kilobytes
    long, which would otherwise only surface three retries later as a generic "body is not JSON"
    error from the base class. Checking for the key before any network call turns that into an
    immediate, specific error naming the actual missing piece.

    ``build_request`` requires ``state``, a two-digit state FIPS code, and accepts an optional
    ``county`` three-digit FIPS code (every tract in the state if omitted), an optional
    ``variables`` sequence of ACS variable codes (default: total population only), and optional
    ``year`` and ``dataset`` overrides (default 2022 and ``"acs/acs5"``). Every request is scoped
    to ``for=tract:*``; there is no path in this class for county- or state-level aggregates.
    Each estimate is requested with its margin of error, because the noise floor resamples an
    estimate within its margin and an estimate staged without one cannot be resampled; a margin
    the API does not return is recorded as missing, never as zero. When the API answers that one
    of those margins is an unknown variable, :meth:`fetch` asks again once with the estimates
    alone, and every margin is then recorded as missing.

    **As-of mode.** The 5-year survey is republished every December or so, and the API serves
    every year. In a run with an as-of date (see :mod:`beacon.sources.vintages`) ``year`` defaults
    to the latest 5-year release public strictly before that date, and a later year is refused
    with an error naming the latest allowed year and its release date. An as-of date on or
    before the earliest release held (2022-12-08, the 2017-2021 release) is refused. Always, with
    or without a date, ``dataset`` must be exactly one of :data:`ALLOWED_DATASETS` and ``year``
    four digits, and the URL requested is ``https://api.census.gov/data/<year>/<dataset>`` and
    nothing else. Without an as-of date ``year`` defaults to 2022 as always.

    The response body is the ACS API's usual array-of-arrays: a header row of variable and
    geography codes followed by one row per tract with no field names attached. ``parse`` zips
    each data row against the header into a dictionary before returning it, because the raw shape
    is a well-known source of off-by-one bugs for anyone new to this API and there is no reason
    to make a caller of this package redo that step. There is no geometry in the response, so
    ``epsg`` is left ``None``; join the returned tract FIPS codes against the ``GEOID`` field from
    :class:`~beacon.sources.tigerweb.CensusTracts` for geometry.
    """

    name = "census_acs"
    description = "American Community Survey 5-year demographic estimates, tract level."
    expects = "json"
    requires_key = True
    #: The run proceeds without this source. A reviewer re-running this repository will not have
    #: a Census key, and the CDC SVI service already supplies tract-level vulnerability together
    #: with its own margin-of-error fields, which is what the noise floor is computed from. ACS
    #: adds raw variables and finer control, so losing it narrows the analysis rather than
    #: preventing it. The reduction is stated in the run record rather than passed over.
    optional = True
    probe_params = {"state": "48", "county": "201"}

    #: What build_request (and parse, which re-reads year/dataset to build the echoed url)
    #: actually consult in **params. Declared for the same reason as
    #: beacon/sources/cms_hospitals.py::Hospitals.PARAMETERS: without this, describe_source
    #: falls back to introspecting fetch's signature, whose only named parameter is
    #: 'manifest', and an agent choosing how to scope a query gets told nothing truthful about
    #: what this source actually accepts.
    PARAMETERS: ClassVar[dict[str, str]] = {
        "state": (
            "Two-digit Census state FIPS code, e.g. '48' for Texas. Required -- "
            "build_request raises ValueError without it; there is no nationwide default "
            "because a nationwide tract-level query is prohibitively large."
        ),
        "county": (
            "Three-digit county FIPS code within the state, e.g. '201' for Harris County. "
            "Optional; every tract in the state is returned if omitted, which can be well "
            "over a thousand rows for a large state -- a county-scale analysis should "
            "always pass this."
        ),
        "year": (
            "Four-digit ACS release year, e.g. 2022. Defaults to DEFAULT_YEAR (2022) if "
            "omitted."
        ),
        "dataset": (
            "ACS API dataset path, exactly one of: acs/acs5 (the default, 5-year estimates), "
            "acs/acs5/subject, acs/acs5/profile, acs/acs5/cprofile. Any other value is refused. "
            "Every query here is tract-level (for=tract:*), which only the 5-year survey "
            "publishes."
        ),
        "variables": (
            "Sequence of ACS variable codes to request, e.g. ('NAME', 'B01003_001E'). "
            "Defaults to DEFAULT_VARIABLES (NAME and total population, B01003_001E) if "
            "omitted; each additional code adds one more column to every returned tract row. "
            "Each estimate's margin of error (B01003_001M for B01003_001E) is requested with "
            "it, without being asked for; a margin the API does not return is left missing."
        ),
        "margins": (
            "Whether to request each estimate's margin of error with it. Defaults to true. "
            "If the API does not know one of those margins the request is made again once "
            "without them, and the margins are left missing. Without margins the noise floor "
            "cannot resample the estimates."
        ),
    }

    #: Harris County, TX, in this source's own keyword arguments rather than a WHERE clause --
    #: this source takes state/county FIPS directly as separate parameters, not a query
    #: string, so the working example is the parameter pair itself, matching probe_params
    #: above.
    COUNTY_FILTER_EXAMPLE: str | None = "state='48', county='201'"

    def __init__(
        self, cache_dir: str | Path | None = None, *, cache_max_age: float = 0.0
    ) -> None:
        api_key = os.environ.get("CENSUS_API_KEY")
        if not api_key:
            raise RuntimeError(
                "AmericanCommunitySurvey requires the CENSUS_API_KEY environment variable to be "
                "set. A keyless request does not fail at the HTTP layer: api.census.gov answers "
                "it with HTTP 200 and an HTML 'Missing Key' page, which would only be caught "
                "later as an opaque body-parsing error. Set CENSUS_API_KEY before constructing "
                "this source."
            )
        self._api_key = api_key
        super().__init__(cache_dir=cache_dir, cache_max_age=cache_max_age)

    def _release_year(self, year: Any, dataset: Any, given: bool) -> Any:
        """The ``year`` this call asks for: the default, or the date's ceiling, or a refusal.

        ``year`` is what the call passed, or the module default when it passed none; ``given``
        says whether it passed one. Without an as-of date this returns ``year`` as it always was
        (:func:`acs_url` still refuses a malformed one). With one, the dataset must be an allowed
        path, the default is the latest 5-year release public before the date, and a later year
        raises :class:`~beacon.sources.vintages.VintageError`.
        """
        if self.as_of is None:
            return year
        check_dataset(dataset)
        if not given or year is None:
            return vintages.acs_latest_year(self.as_of).detail["year"]
        number = int(check_year(year))
        vintages.acs_year_allowed(number, self.as_of)
        return year

    def build_request(self, **params: Any) -> tuple[str, dict[str, Any]]:
        state = params.get("state")
        if not state:
            raise ValueError(
                "AmericanCommunitySurvey.build_request requires a 'state' FIPS code; there is no "
                "sensible default because a nationwide tract query is prohibitively large"
            )
        county = params.get("county")
        dataset = params.get("dataset", DEFAULT_DATASET)
        year = self._release_year(params.get("year", DEFAULT_YEAR), dataset, "year" in params)
        variables = list(params.get("variables", DEFAULT_VARIABLES))
        if params.get("margins", True):
            variables = with_margins(variables)

        url = acs_url(year, dataset)
        geo_filter = f"state:{state}+county:{county}" if county else f"state:{state}"
        query = {
            "get": ",".join(variables),
            "for": "tract:*",
            "in": geo_filter,
            "key": self._api_key,
        }
        return url, query

    def _worth_retrying(self, exc: BaseException) -> bool:
        """An HTTP 400 that names an unknown variable is not asked again unchanged.

        The same request is refused the same way every time. :meth:`fetch` changes it instead.
        """
        refused = isinstance(exc, requests.HTTPError) and _unknown_variables(str(exc)) is not None
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return not (refused and status == 400)

    def fetch(self, manifest: Manifest, **params: Any) -> Payload | None:
        """Fetch, asking again once without margins if the API does not know one it was sent.

        A table or a vintage may not publish the margin of an estimate it publishes. The API
        then answers the whole request with HTTP 400 naming the margin, and the estimates would
        be lost with it. The request is made once more with the estimates alone, and
        :meth:`parse` records every margin as missing. The failed attempt stays in the manifest,
        marked recovered, because the estimates it was after did arrive. A 400 that names a
        variable the caller asked for, or any other failure, is not retried this way.
        """
        self._bind_as_of(manifest)
        if self.as_of is not None:
            self._record_release(manifest, params)
        first = len(manifest.fetches)
        payload = super().fetch(manifest, **params)
        if payload is not None:
            return payload
        failed = next(
            (f for f in reversed(manifest.fetches[first:]) if f.source == self.name and not f.ok),
            None,
        )
        unknown = _unknown_variables(failed.error) if failed is not None else None
        if failed is None or failed.http_status != 400 or unknown is None:
            return None
        sent = self.build_request(**params)[1]["get"].split(",")
        bare = self.build_request(**{**params, "margins": False})[1]["get"].split(",")
        added = {code.upper() for code in sent} - {code.upper() for code in bare}
        if not added or (unknown and not added & set(unknown)):
            return None
        manifest.note(
            f"{self.name}: the API does not know {', '.join(unknown) or 'a margin of error'}; "
            "asking again with the estimates alone"
        )
        retried = super().fetch(manifest, **{**params, "margins": False})
        if retried is not None:
            failed.recovered = True
            manifest.note(
                f"{self.name} arrived without margins of error: the first request is marked "
                "recovered and stays in the record, and every margin is missing"
            )
        return retried

    def _record_release(self, manifest: Manifest, params: dict[str, Any]) -> None:
        """Say on the manifest which release an as-of run is served, or record why none is.

        A refusal (a year later than the date allows, a date before the earliest release) is put
        on the manifest as a failed fetch and re-raised, so the run's record shows the source did
        not arrive.
        """
        dataset = params.get("dataset", DEFAULT_DATASET)
        try:
            year = self._release_year(params.get("year", DEFAULT_YEAR), dataset, "year" in params)
            release = vintages.release_for(self.name, self.as_of)
        except AcquisitionError as exc:
            vintages.record_failure(
                manifest, self.name, f"{_API}/refused", exc, optional=self.optional
            )
            raise
        asked = (
            "the default for this date"
            if params.get("year") is None
            else f"the year asked for ({params['year']})"
        )
        vintages.note_once(
            manifest,
            f"{self.name}: as-of release served (as_of {self.as_of.isoformat()}): ACS 5-year "
            f"year {year}, {asked}; the latest release public before the date is "
            f"{release['release']}, released {release['public']} ({release['citation']})",
        )

    def parse(self, body: Any, **params: Any) -> Payload:
        if not isinstance(body, list) or len(body) < 1:
            raise AcquisitionError(
                f"{self.name} returned a JSON body that is not a non-empty array: {body!r}"
            )
        header, *rows = body
        records = [dict(zip(header, row)) for row in rows]
        # Every estimate asked for carries its margin key. One the API did not return, or that
        # the request limit left out, is missing: a margin of zero would claim the estimate has
        # no sampling error, and the noise floor would then hold it still.
        estimates = [str(c) for c in params.get("variables", DEFAULT_VARIABLES)]
        margins = [m for m in (acs_margin_of(c) for c in estimates) if m is not None]
        for record in records:
            for margin in margins:
                if record.get(margin) is None:
                    record[margin] = None
        dataset = params.get("dataset", DEFAULT_DATASET)
        year = self._release_year(params.get("year", DEFAULT_YEAR), dataset, "year" in params)
        return Payload(
            data=records,
            source=self.name,
            url=acs_url(year, dataset),
            body_type="json",
            n_records=len(records),
        )
