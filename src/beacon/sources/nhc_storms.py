"""Currently active tropical cyclones from the NOAA National Hurricane Center.

CurrentStorms.json is the machine-readable form of the NHC's public tropical weather outlook:
every system the NHC is actively issuing advisories for in the Atlantic and eastern and central
Pacific basins, updated on the same cadence as the advisories themselves. It answers what storms
exist right now, which is a different question from a historical storm-track dataset and is not
interchangeable with one.
"""

from __future__ import annotations

from typing import Any, ClassVar

from beacon.errors import AcquisitionError
from beacon.sources.as_of import filter_records
from beacon.sources.base import Payload, Source
from beacon.sources.registry import register

_STORMS_URL = "https://www.nhc.noaa.gov/CurrentStorms.json"

#: The date fields the as-of filter reads, in order of preference. ``lastUpdate`` is when the
#: storm's latest advisory package was issued; ``publicAdvisory.issuance`` is the same instant on
#: the public advisory, read when ``lastUpdate`` is absent.
_ISSUED_FIELDS = ("lastUpdate", "publicAdvisory.issuance")


def _issued(storm: Any) -> list[Any]:
    """The candidate issuance dates of one storm record, in order of preference."""
    if not isinstance(storm, dict):
        return []
    advisory = storm.get("publicAdvisory")
    return [storm.get("lastUpdate"), advisory.get("issuance") if isinstance(advisory, dict) else None]


@register
class ActiveStorms(Source):
    """Currently active NHC-tracked storms, as a flat JSON list, not GeoJSON.

    The body is a plain JSON object with a single top-level key, ``activeStorms``, holding a list
    of storm records; it is not a GeoJSON FeatureCollection despite describing point locations,
    so ``expects`` is ``"json"`` rather than ``"geojson"`` and ``parse`` checks the shape it
    actually needs (the ``activeStorms`` key) itself. Each record carries its position twice: as
    compass-formatted strings meant for display (``"latitude": "20.7N"``, ``"longitude":
    "168.9W"``) and as signed decimal degrees meant for computation (``"latitudeNumeric"``,
    ``"longitudeNumeric"``). Use the numeric pair; the display pair is not a parseable number and
    its hemisphere letter is easy to drop by accident. NOAA's own products treat these
    coordinates as WGS84 decimal degrees, so this class reports ``epsg=4326``, but that is this
    class's judgment about NOAA's convention, not a format rule the way it is for GeoJSON.

    An empty ``activeStorms`` list is a normal, common response: most of the year, and even
    during part of the Atlantic hurricane season, no system is active. It is not a failure and
    this class does not treat it as one.

    **As-of mode.** In a run with an as-of date (see :mod:`beacon.sources.as_of`) only the
    storms whose latest advisory was issued strictly before that date are returned, by
    ``lastUpdate`` and then ``publicAdvisory.issuance``. A storm's record is its latest
    advisory, so a storm still active after the date is removed whole, however early it formed;
    a storm record with neither date is removed too. The counts are on the payload and the
    manifest.
    """

    name = "nhc_active_storms"
    description = "Currently active tropical cyclones tracked by NOAA's National Hurricane Center."
    expects = "json"
    as_of_filtered = True
    #: Active storms. Yesterday's copy of "what is happening now" is not a cheaper answer.
    cacheable: bool = False
    #: build_request takes no parameters -- CurrentStorms.json is always the whole, and
    #: already small, current set. Empty is the correct, deliberate probe here, not an
    #: oversight.
    probe_params = {}

    #: Declared as an explicit empty dict, not omitted, because build_request and parse below
    #: read nothing at all from **params -- CurrentStorms.json takes no query parameters and
    #: always answers with the complete, already-small current set of active storms. An
    #: omitted PARAMETERS would be indistinguishable from an oversight; this states plainly
    #: that the absence of parameters was checked, not missed.
    #:
    #: Note for whoever next reads describe_source's output for this source: it still reports
    #: the fetch(self, manifest, **params) signature -- i.e. ['manifest'] -- for this class,
    #: the same as it would if PARAMETERS were missing entirely, because
    #: beacon/agent/tools.py::_source_parameters tests the attribute with a plain truthiness
    #: check (``if value:``) and an empty dict is falsy, so it falls through to that signature
    #: fallback exactly as if nothing had been declared. That is a narrower, separate gap in
    #: the fallback itself, not something a source module can correct by declaring more here;
    #: fixing it would mean editing beacon/agent/tools.py, which is out of scope for this
    #: module. PARAMETERS = {} is still the honest, correct statement for this source to make.
    PARAMETERS: ClassVar[dict[str, str]] = {}

    #: No county filter exists, and none is needed -- there is nothing to narrow. This
    #: endpoint has no bbox, where clause, or state/county scoping of any kind; it always
    #: answers with every currently active storm, which is at most a handful of records.
    COUNTY_FILTER_EXAMPLE: str | None = None

    def build_request(self, **params: Any) -> tuple[str, dict[str, Any]]:
        return _STORMS_URL, {}

    def parse(self, body: Any, **params: Any) -> Payload:
        if not isinstance(body, dict) or "activeStorms" not in body:
            raise AcquisitionError(
                f"{self.name} returned a JSON body with no 'activeStorms' member: {body!r}"
            )
        storms = body["activeStorms"]
        if not isinstance(storms, list):
            raise AcquisitionError(
                f"{self.name} 'activeStorms' member is a {type(storms).__name__}, not a list"
            )
        removed_by_date = None
        if self.as_of is not None:
            storms, removed_by_date = filter_records(
                storms, _issued, self.as_of, fields=_ISSUED_FIELDS
            )
            body = {**body, "activeStorms": storms}
        return Payload(
            data=body,
            source=self.name,
            url=_STORMS_URL,
            body_type="json",
            epsg=4326,
            n_records=len(storms),
            as_of=removed_by_date,
        )
