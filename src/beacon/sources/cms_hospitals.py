"""CMS-certified hospital facility records from the CMS Provider Data datastore API.

CMS, the Centers for Medicare & Medicaid Services, publishes the "Hospital General Information"
dataset as the authoritative record of which hospitals participate in Medicare, alongside the
same overall quality star rating shown on the public Care Compare site. It replaces the retired
HIFLD hospitals layer as this package's hospital source; HIFLD's own hospitals layer is
deprecated and its endpoint now answers with "Invalid URL", so it is not usable regardless of
preference.
"""

from __future__ import annotations

from typing import Any, ClassVar

from beacon.errors import AcquisitionError
from beacon.sources.base import Payload, Source
from beacon.sources.registry import register

_DATASTORE_URL = "https://data.cms.gov/provider-data/api/1/datastore/query/xubh-q36u/0"


@register
class Hospitals(Source):
    """CMS-certified hospital facility records, one row per hospital, with no geometry.

    Queried from the CMS Provider Data datastore API against the "Hospital General Information"
    dataset's stable short identifier (``xubh-q36u``), not against the dataset's CSV
    ``downloadURL``: the CSV link is generated per release and was observed to embed a content
    hash and timestamp that change whenever CMS republishes the dataset, while the short
    identifier used here is the dataset's durable handle and has been stable across releases.

    Important limitation: this dataset carries facility identity, address text (street, city,
    state, ZIP, county name), phone number, ownership type, and the Care Compare quality ratings,
    but it does not carry latitude or longitude. CMS does not publish geocoded coordinates for
    this dataset. A caller that needs point geometry for mapping or spatial joins must geocode
    the address fields separately; this class does not do that, and ``epsg`` is left ``None``
    rather than set to a value that would imply geometry exists.

    ``build_request`` accepts an optional two-letter ``state`` postal abbreviation (for example
    ``"FL"``) to filter server-side, an optional ``limit`` (default 500), and ``count_only`` to
    request just the row count via the datastore API's ``count=true&results=false`` mode instead
    of the records themselves, mirroring the cheap-sizing pattern the ArcGIS-backed sources use
    with ``returnCountOnly``. Leaving ``state`` unset returns hospitals nationwide.
    """

    name = "cms_hospitals"
    description = "CMS-certified hospital facility records from CMS Provider Data."
    expects = "json"
    #: Texas, count only: the datastore API's count=true&results=false mode, so the probe
    #: gets a row count back without pulling any facility records.
    probe_params = {"state": "TX", "count_only": True}

    #: What this source actually reads, taken from ``build_request`` below rather than from a
    #: signature. Declared because a source that does not say what it takes gets guessed at: the
    #: ArcGIS sources reported their parameters as ``["manifest"]`` until this was added to them,
    #: and an agent filtered a county query four different plausible ways, every one silently
    #: dropped, before the whole national table came back.
    PARAMETERS: ClassVar[dict[str, str]] = {
        "state": (
            "Two-letter postal abbreviation, e.g. 'TX'. This dataset filters by STATE only -- "
            "there is no county field, so a county-scale analysis fetches the state and then "
            "narrows by the facility coordinates or by a spatial join against county geometry."
        ),
        "limit": "Maximum records to return (default 500).",
        "count_only": "Ask how many records match without fetching them.",
    }

    #: No county filter exists on this dataset; see ``PARAMETERS['state']``.
    COUNTY_FILTER_EXAMPLE: str | None = None

    def build_request(self, **params: Any) -> tuple[str, dict[str, Any]]:
        if params.get("count_only"):
            query: dict[str, Any] = {"results": "false", "count": "true"}
        else:
            query = {"limit": params.get("limit", 500)}
        state = params.get("state")
        if state is not None:
            query["conditions[0][property]"] = "state"
            query["conditions[0][value]"] = state
            query["conditions[0][operator]"] = "="
        return _DATASTORE_URL, query

    def parse(self, body: Any, **params: Any) -> Payload:
        if not isinstance(body, dict):
            raise AcquisitionError(f"{self.name} returned a non-object JSON body: {body!r}")

        if params.get("count_only"):
            count = body.get("count")
            if count is None:
                raise AcquisitionError(f"{self.name} count query returned no 'count' member")
            return Payload(
                data=body, source=self.name, url=_DATASTORE_URL, body_type="json", n_records=count
            )

        results = body.get("results")
        if not isinstance(results, list):
            raise AcquisitionError(
                f"{self.name} returned a JSON body with no 'results' list: {list(body.keys())!r}"
            )
        return Payload(
            data=body,
            source=self.name,
            url=_DATASTORE_URL,
            body_type="json",
            n_records=len(results),
        )
