"""The source contract.

Acquisition is the stage where a wrong answer is cheapest to produce and hardest to notice,
so the contract is deliberately strict about three things.

**Validate the body, never the status code.** ``requests`` reports success for any 2xx. Public
endpoints routinely answer an unauthenticated or malformed request with HTTP 200 and an HTML
error page. A check that reads only the status code records that as a success and the run
then computes on nothing. Every fetch here asserts that the parsed body is the type the source
promised.

**Retry, then fall back, then fail closed.** Transient failures are retried with backoff. If a
cache entry exists it is used and marked as such, because a result computed from cached data is
a different result and must be labelled. If neither works the fetch is recorded as failed and
the run cannot silently proceed.

**Record everything.** Every attempt lands in the manifest whether it succeeded or not, with
the wall-clock cost, so the run can be audited and its runtime understood.
"""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, ClassVar, Literal

import requests
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from beacon.errors import AcquisitionError
from beacon.manifest import Fetch, Manifest
from beacon.sources import as_of as as_of_filter

def _describe_age(seconds: float | None) -> str:
    """How old a cached payload is, in the largest unit that still reads exactly."""
    if seconds is None:
        return "an unknown time"
    if seconds < 90:
        return f"{int(seconds)} seconds"
    if seconds < 5400:
        return f"{seconds / 60:.0f} minutes"
    if seconds < 172800:
        return f"{seconds / 3600:.0f} hours"
    return f"{seconds / 86400:.1f} days"


USER_AGENT = "beacon-geoagent/0.1 (research; https://github.com/mustafasameen/beacon)"


def _body_head(response: Any) -> str:
    """The start of an error response's body, worded for the failure record; empty if it has none.

    ``requests`` words an HTTP failure from the status and the URL alone, so a service that says
    in its body what was wrong with the request (an unknown variable, a bad geography) would
    otherwise have that left out of the record.
    """
    head = str(getattr(response, "text", "") or "")[:200].replace("\n", " ").strip()
    return f" (first 200 characters of the body: {head!r})" if head else ""

#: A credential carried in a query string, as some services require: ``key=``, ``api_key=``,
#: ``token=``. The failure text ``requests`` writes quotes the whole URL, query string included.
_CREDENTIAL_IN_QUERY = re.compile(
    r"(?i)([?&](?:key|api_?key|token|access_token|apikey)=)[^&\s'\")]+"
)


def without_credentials(text: str) -> str:
    """``text`` with any credential in a quoted URL's query string replaced by ``[redacted]``."""
    return _CREDENTIAL_IN_QUERY.sub(r"\1[redacted]", text)


BodyType = Literal["json", "geojson", "raster", "text"]


@dataclass
class Payload:
    """What a source returns, with enough context to interpret it."""

    data: Any
    source: str
    url: str
    body_type: BodyType
    #: EPSG code the payload is in, where the source declares or specifies one.
    epsg: int | None = None
    from_cache: bool = False
    #: Age of the cached entry this payload was read from, in seconds. ``None`` on a live fetch.
    age_seconds: float | None = None
    n_records: int | None = None
    #: True when the service says more records match than it returned. Only meaningful on a
    #: deliberately paged request; an unpaged request that overflows raises instead.
    has_more: bool = False
    #: What the as-of filter did to this payload (see :mod:`beacon.sources.as_of`): the date,
    #: the date fields read, and how many records were seen, kept and removed. ``None`` when no
    #: filter ran, which is every payload of a run without an as-of date.
    as_of: dict[str, Any] | None = None


class Source(ABC):
    """Base class for every data source.

    Subclasses implement :meth:`build_request` and :meth:`parse`. The fetch loop, validation,
    retry, caching and manifest recording are handled here so that no source can quietly skip
    them.
    """

    #: Short stable identifier, used in the manifest and in error messages.
    name: str = ""
    #: Human-readable description of what the source provides.
    description: str = ""
    #: What the body must parse as. A mismatch is an error, not a warning.
    expects: BodyType = "json"
    #: True when the source cannot be reached without a credential. The pipeline must
    #: degrade to a stated, reduced result rather than failing outright.
    requires_key: bool = False
    #: The run may proceed without this source.
    optional: bool = False
    #: Whether a payload from this source may be reused between runs. False for live feeds --
    #: an active storm, a current fire perimeter, a recent-earthquake window -- where the whole
    #: content of the answer is that it is current, and a day-old copy is not a cheaper version
    #: of it but a wrong one. It also covers a source whose request carries a timestamp: the
    #: cache key is the request, so such a source would miss every read and write a new entry
    #: every call, filling the directory with copies nothing can ever hit.
    cacheable: bool = True
    #: Seconds before a single attempt is abandoned.
    timeout: float = 45.0
    #: Number of attempts before falling back to cache. Five rather than three, because the
    #: backoff below is exponential and three attempts buys only about three seconds of
    #: patience. A DNS resolution failure against a federal host lasted longer than that twice
    #: in one day of development and took down a run that would otherwise have succeeded. This
    #: is the "API timeouts" robustness case this project is evaluated on.
    max_attempts: int = 5
    #: Longest single backoff, in seconds. Caps the exponential so a slow source cannot stall a
    #: run indefinitely: five attempts is at most about half a minute of waiting.
    max_backoff: float = 16.0
    #: Representative parameters for a liveness probe, cheap enough to run against every
    #: source in a single check. Prefer a count-only or single-point request over one that
    #: returns geometry. A source whose probe would be expensive should still set something
    #: small rather than nothing, since an unprobed source is indistinguishable from a dead one.
    probe_params: ClassVar[dict[str, Any]] = {}
    #: True for a source that drops, when its run has an as-of date, the records dated on or after
    #: it (see :mod:`beacon.sources.as_of`). A source that leaves this False is unchanged by the
    #: date: it serves a fixed release, or answers for a time window the request names itself.
    as_of_filtered: ClassVar[bool] = False
    #: The as-of date of the fetch in progress, read from the manifest at the start of
    #: :meth:`fetch`. ``None`` outside a fetch and for a run without one.
    as_of: date | None = None

    def __init__(
        self, cache_dir: str | Path | None = None, *, cache_max_age: float = 0.0
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        #: Seconds a cached payload may be reused ahead of the network. Zero keeps the cache
        #: as a fallback only, which is what it was before this existed and what a measurement
        #: run wants: a run served from disk did not measure whether the service was up.
        self.cache_max_age = max(0.0, float(cache_max_age))

    # -- to implement ------------------------------------------------------------

    @abstractmethod
    def build_request(self, **params: Any) -> tuple[str, dict[str, Any]]:
        """Return ``(url, query_params)`` for the given call."""

    @abstractmethod
    def parse(self, body: Any, **params: Any) -> Payload:
        """Turn a validated body into a :class:`Payload`."""

    # -- the fetch loop ----------------------------------------------------------

    def fetch(self, manifest: Manifest, **params: Any) -> Payload | None:
        """Acquire the source, recording the attempt on ``manifest``.

        Returns ``None`` when acquisition failed. Callers must check; the manifest will
        also refuse to be marked complete.
        """
        self._bind_as_of(manifest)
        url, query = self.build_request(**params)
        expected = self.expected_body_type(**params)
        started = time.monotonic()

        # Before the network. A repeated fetch of an annual-release dataset costs minutes and
        # returns the identical bytes; the four minutes tract boundaries take is paid once a
        # day rather than once a run. Recorded as a fetch like any other, with the age of what
        # was served, because a reader has to be able to see that the network was not asked.
        fresh = self._fresh_cache(url, query)
        if fresh is not None:
            manifest.record_fetch(
                Fetch(
                    source=self.name,
                    url=url,
                    ok=True,
                    seconds=round(time.monotonic() - started, 2),
                    body_type=fresh.body_type,
                    n_records=fresh.n_records,
                    from_cache=True,
                    cache_age_seconds=round(fresh.age_seconds or 0.0, 1),
                    attempts=0,
                    optional=self.optional,
                )
            )
            manifest.note(
                f"{self.name} was served from a cached fetch "
                f"{_describe_age(fresh.age_seconds)} old; the network was not asked"
            )
            return fresh
        last_error: str | None = None
        status: int | None = None
        attempts_made = 0

        def _attempt() -> Any:
            # One HTTP round trip; any exception here is what Retrying below retries on.
            nonlocal status, attempts_made
            attempts_made += 1
            response = requests.get(
                url,
                params=query,
                timeout=self.timeout,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": self._accept_header(expected),
                },
            )
            status = response.status_code
            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                raise requests.HTTPError(f"{exc}{_body_head(response)}", response=response) from exc
            return self._validate(response, expected)

        # Built fresh per call rather than a class-level @retry decorator, because max_attempts
        # and max_backoff are instance attributes a caller can change per source (the fetch tool
        # drops max_attempts to 1 mid-run for its paged flood-zone fetch). tenacity's defaults
        # (retry on any Exception; wait_exponential's min=0) reproduce the calibrated
        # min(2 ** (attempt - 1), max_backoff) this replaces exactly: 1s/2s/4s/8s across five
        # attempts, ~15s total patience.
        retryer = Retrying(
            stop=stop_after_attempt(self.max_attempts),
            wait=wait_exponential(multiplier=1, max=self.max_backoff),
            retry=retry_if_exception(self._worth_retrying),
            reraise=True,
        )
        try:
            body = retryer(_attempt)
        except Exception as exc:  # noqa: BLE001 - every failure mode is recorded
            last_error = without_credentials(f"{type(exc).__name__}: {exc}")
        else:
            payload = self.parse(body, **params)
            self._write_cache(payload, url, query)
            manifest.record_fetch(
                Fetch(
                    source=self.name,
                    url=url,
                    ok=True,
                    seconds=round(time.monotonic() - started, 2),
                    http_status=status,
                    body_type=payload.body_type,
                    n_records=payload.n_records,
                    attempts=attempts_made,
                    optional=self.optional,
                )
            )
            self._record_as_of(manifest, payload)
            return payload

        cached = self._read_cache(url, query)
        if cached is not None:
            cached.from_cache = True
            manifest.record_fetch(
                Fetch(
                    source=self.name,
                    url=url,
                    ok=True,
                    seconds=round(time.monotonic() - started, 2),
                    http_status=status,
                    body_type=cached.body_type,
                    n_records=cached.n_records,
                    from_cache=True,
                    cache_age_seconds=(
                        None if cached.age_seconds is None else round(cached.age_seconds, 1)
                    ),
                    attempts=self.max_attempts,
                    error=f"live fetch failed, served from cache ({last_error})",
                    optional=self.optional,
                )
            )
            manifest.note(
                f"{self.name} was served from cache; the result does not reflect live data"
            )
            return cached

        manifest.record_fetch(
            Fetch(
                source=self.name,
                url=url,
                ok=False,
                seconds=round(time.monotonic() - started, 2),
                http_status=status,
                attempts=self.max_attempts,
                error=last_error,
                optional=self.optional,
            )
        )
        return None

    def _bind_as_of(self, manifest: Manifest) -> None:
        """Take the run's as-of date from its manifest, so ``build_request`` and ``parse`` see it.

        Read on every fetch rather than at construction, so a source built once and used by two
        runs with different dates cannot carry one run's cutoff into the other. A date that does
        not parse raises, which fails the fetch: a filter that cannot be applied is not skipped.
        """
        self.as_of = as_of_filter.parse_as_of(getattr(manifest, "as_of", None))

    def _record_as_of(self, manifest: Manifest, payload: Payload) -> None:
        """Say on the manifest that the as-of filter ran, and what it removed."""
        if payload.as_of is None:
            return
        manifest.as_of_filters.append({"source": self.name, **payload.as_of})
        manifest.note(as_of_filter.describe(self.name, payload.as_of))

    def _worth_retrying(self, exc: BaseException) -> bool:
        """Whether asking again with the same request could succeed after this failure.

        True for every failure here: a timeout, a reset connection and a busy service all clear
        on their own. A source whose service rejects a request in a way that repeats until the
        request itself changes, and that can change it, overrides this so the attempts are not
        spent on an answer that cannot differ.
        """
        return True

    # -- validation --------------------------------------------------------------

    def expected_body_type(self, **params: Any) -> BodyType:
        """What this particular request should parse as.

        Defaults to the class-wide :attr:`expects`, which is right for a source that always
        returns the same kind of body. Override it when one source answers different requests
        with different types, so that validation checks the response actually asked for rather
        than the one the class usually returns.
        """
        return self.expects

    def _accept_header(self, expected: BodyType | None = None) -> str:
        expected = expected or self.expects
        return {
            "json": "application/json",
            "geojson": "application/geo+json, application/json",
            "raster": "image/tiff, application/octet-stream",
            "text": "text/plain",
        }[expected]

    def _validate(self, response: requests.Response, expected: BodyType | None = None) -> Any:
        """Assert the body is what the source promised.

        A 200 carrying HTML is the specific failure this guards against.
        """
        expected = expected or self.expects
        if expected in ("json", "geojson"):
            try:
                body = response.json()
            except (ValueError, json.JSONDecodeError) as exc:
                head = response.text[:200].replace("\n", " ")
                raise AcquisitionError(
                    f"{self.name} returned HTTP {response.status_code} but the body is not JSON "
                    f"({response.headers.get('Content-Type', 'unknown type')}). "
                    f"First 200 characters: {head!r}"
                ) from exc

            if isinstance(body, dict) and "error" in body:
                raise AcquisitionError(f"{self.name} returned an error object: {body['error']}")

            if expected == "geojson":
                if not isinstance(body, dict) or "type" not in body:
                    raise AcquisitionError(
                        f"{self.name} promised GeoJSON but the body has no 'type' member"
                    )
            return body

        if expected == "raster":
            content_type = response.headers.get("Content-Type", "")
            if "html" in content_type.lower():
                raise AcquisitionError(
                    f"{self.name} promised a raster but returned {content_type}"
                )
            return response.content

        return response.text

    # -- cache -------------------------------------------------------------------

    def _cache_path(self, url: str, query: dict[str, Any]) -> Path | None:
        if self.cache_dir is None or not self.cacheable:
            return None
        # A payload filtered to a date is not the payload for the request alone, and the cache
        # key is the request: it would be served to a run with no date, or with another.
        if self.as_of is not None and self.as_of_filtered:
            return None
        import hashlib

        key = hashlib.sha256(f"{url}?{sorted(query.items())}".encode()).hexdigest()[:16]
        return self.cache_dir / self.name / f"{key}.json"

    def _write_cache(self, payload: Payload, url: str, query: dict[str, Any]) -> None:
        path = self._cache_path(url, query)
        if path is None or payload.body_type == "raster":
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "data": payload.data,
                    "epsg": payload.epsg,
                    "body_type": payload.body_type,
                    "n_records": payload.n_records,
                    "fetched_at": time.time(),
                },
                default=str,
            )
        )

    def _read_cache(self, url: str, query: dict[str, Any]) -> Payload | None:
        path = self._cache_path(url, query)
        if path is None or not path.exists():
            return None
        raw = json.loads(path.read_text())
        fetched_at = raw.get("fetched_at")
        return Payload(
            data=raw["data"],
            source=self.name,
            url=url,
            body_type=raw["body_type"],
            epsg=raw.get("epsg"),
            n_records=raw.get("n_records"),
            from_cache=True,
            age_seconds=None if fetched_at is None else max(0.0, time.time() - fetched_at),
        )

    def _fresh_cache(self, url: str, query: dict[str, Any]) -> Payload | None:
        """A cached payload young enough to serve without asking the network.

        Separate from :meth:`_read_cache`, which answers a different question: that one is
        reached only once the live fetch has already failed and takes an entry of any age,
        because stale data beats no data when the alternative is a dead run. This one runs
        before the network is touched at all, so it has to be strict -- an entry with no
        recorded fetch time is not fresh, whatever else it is.
        """
        if self.cache_max_age <= 0:
            return None
        cached = self._read_cache(url, query)
        if cached is None or cached.age_seconds is None:
            return None
        return cached if cached.age_seconds <= self.cache_max_age else None


class ArcGISFeatureSource(Source):
    """Base for the many hazard and infrastructure layers published as ArcGIS FeatureServers.

    Handles the conventions shared by all of them: the ``query`` endpoint, GeoJSON output,
    a bounding-box spatial filter, paging via ``offset`` and ``page_size``, and the
    record-count limit that silently truncates a response. ``exceededTransferLimit`` is
    checked once, here, rather than in every subclass: a truncated layer looks like a
    complete small one.
    """

    expects = "geojson"
    #: Service layer URL, ending in the layer index.
    service_url: str = ""
    #: EPSG the service is asked to return. 4326 keeps GeoJSON conformant.
    out_epsg: int = 4326
    #: Decimal places of coordinate precision to ask the service for when geometry is
    #: returned (``geometryPrecision``), and the generalisation tolerance in the request's
    #: units (``maxAllowableOffset``). ``None`` asks for the service's full precision. A
    #: source whose polygons are drawn at survey detail sets these: FEMA's flood zones came
    #: back at 39 KB per feature at full precision and the service failed on any page larger
    #: than a handful of features, while at five decimals and a 20 m tolerance a 215-feature
    #: page was 315 KB and took two seconds.
    geometry_precision: int | None = None
    simplify_tolerance: float | None = None
    #: Whether a response the service truncated is completed by paging automatically, rather
    #: than refused. Refusal is the safe default: a partial layer looks like a complete one.
    #: A source that sets this knows its layer is large and pages well.
    auto_page: bool = False
    #: Page size used when paging automatically. The service's own maxRecordCount caps it.
    default_page_size: int = 500
    #: Every keyword :meth:`build_request` actually reads, mapped to a one-line description of
    #: what it does. This exists because of a failure a live agent run actually hit: with no
    #: ``PARAMETERS`` declared, :func:`~beacon.agent.tools._source_parameters` fell back to
    #: introspecting ``fetch``'s signature, and ``Source.fetch(self, manifest, **params)`` has
    #: exactly one named parameter -- ``manifest`` -- because ``**params`` is excluded from a
    #: signature by construction. Every ArcGIS source reported ``["manifest"]`` as its only
    #: accepted parameter to an agent trying to learn how to filter a county-scale query, and
    #: the agent could not have gotten this right by reading this class more carefully: the
    #: information was not there. Declaring this dict is what lets
    #: :func:`~beacon.agent.tools._source_parameters` report the truth, and what lets
    #: :func:`~beacon.agent.toolbelt.make_fetch_tool` reject a parameter this class would
    #: otherwise accept and silently drop. See ``COUNTY_FILTER_EXAMPLE`` below for the other
    #: half of that failure: even a caller who knew to filter still had to guess which field
    #: name a specific service uses for a county, and every guess was wrong.
    PARAMETERS: ClassVar[dict[str, str]] = {
        "where": (
            "ArcGIS SQL WHERE clause selecting which records match, for example "
            "STCOFIPS='48201'. Defaults to '1=1', which matches every record in the service "
            "nationally -- a county-scale analysis must supply one; see this source's own "
            "COUNTY_FILTER_EXAMPLE for a working clause in this service's own field names."
        ),
        "out_fields": "Comma-separated field names to return, or '*' (the default) for all.",
        "return_geometry": "Whether to return each feature's geometry. Defaults to true.",
        "bbox": (
            "Bounding box spatial filter as (xmin, ymin, xmax, ymax) in bbox_epsg. Features "
            "are matched by intersection with the box, not containment."
        ),
        "bbox_epsg": "EPSG code the bbox coordinates are in. Defaults to 4326.",
        "offset": "Zero-based record offset for paging (sent to the service as resultOffset).",
        "page_size": "Maximum records to return in one page (sent as resultRecordCount).",
        "count_only": (
            "If true, return only the count of matching records, as {'count': n}, rather "
            "than the records themselves -- a cheap way to size a query before fetching "
            "geometry."
        ),
        "precision": (
            "Decimal places of coordinate precision to return (sent as geometryPrecision). "
            "Defaults to the source's own setting; 5 is about a metre."
        ),
        "simplify": (
            "Generalisation tolerance in the coordinate units of the returned geometry (sent "
            "as maxAllowableOffset). Defaults to the source's own setting. Vertices closer "
            "than this are dropped by the service, which is what makes a county of detailed "
            "polygons fetchable."
        ),
    }
    #: A working ``where`` clause selecting Harris County, TX, in this service's own field
    #: names -- concrete enough to adapt rather than a template that still has to be guessed
    #: at. County field names are not shared across services (``STCOFIPS`` here, ``STCNTY``
    #: there, a split ``STATE``/``COUNTY`` pair elsewhere), which is exactly what made the
    #: wrong guesses in the failure above plausible-looking. ``None`` when the service's own
    #: fields carry no county identifier at all, for a source that must be scoped with
    #: ``bbox`` instead; the concrete subclass says which case applies and why.
    COUNTY_FILTER_EXAMPLE: str | None = None
    #: The layer's date fields for the as-of filter, in order of preference: the first one a
    #: record has a readable value for is the record's date. A layer that sets these (and
    #: :attr:`as_of_filtered`) drops, in a run with an as-of date, every feature dated on or
    #: after it, and every feature with none of them readable. Empty for a layer with no date.
    AS_OF_FIELDS: ClassVar[tuple[str, ...]] = ()

    def _filters_by_date(self) -> bool:
        """Whether this fetch drops features by date: an as-of date, and a layer that has dates."""
        return self.as_of is not None and self.as_of_filtered and bool(self.AS_OF_FIELDS)

    def expected_body_type(self, **params: Any) -> BodyType:
        """A count-only query is answered with ``{"count": n}``, which is plain JSON.

        Without this, validation would demand a GeoJSON ``type`` member of a body that
        correctly has none, and every count-only request on every ArcGIS source would fail
        before :meth:`parse` ever saw it. That was once the actual behaviour, for every
        ArcGIS-backed source; the fix is covered by
        ``tests/test_sources.py::test_live_count_only_works_for_arcgis_sources``.
        """
        return "json" if params.get("count_only") else self.expects

    def build_request(self, **params: Any) -> tuple[str, dict[str, Any]]:
        out_fields = params.get("out_fields", "*")
        if self._filters_by_date() and str(out_fields).strip() != "*":
            # The filter reads the date fields, so a request that names its columns still gets
            # them; without them every feature would count as undated and be removed.
            named = [name.strip() for name in str(out_fields).split(",") if name.strip()]
            out_fields = ",".join(named + [f for f in self.AS_OF_FIELDS if f not in named])
        query: dict[str, Any] = {
            "f": "geojson",
            "outFields": out_fields,
            "outSR": self.out_epsg,
            "where": params.get("where", "1=1"),
            "returnGeometry": params.get("return_geometry", True),
        }
        bbox = params.get("bbox")
        if bbox is not None:
            query["geometry"] = ",".join(str(v) for v in bbox)
            query["geometryType"] = "esriGeometryEnvelope"
            query["inSR"] = params.get("bbox_epsg", 4326)
            query["spatialRel"] = "esriSpatialRelIntersects"
        if params.get("offset") is not None:
            query["resultOffset"] = params["offset"]
        if params.get("page_size") is not None:
            query["resultRecordCount"] = params["page_size"]
        if query["returnGeometry"] not in (False, "false"):
            precision = params.get("precision")
            if precision is None:
                precision = self.geometry_precision
            if precision is not None:
                query["geometryPrecision"] = int(precision)
            simplify = params.get("simplify")
            if simplify is None:
                simplify = self.simplify_tolerance
            if simplify is not None:
                query["maxAllowableOffset"] = float(simplify)
        if params.get("count_only"):
            query = {"f": "json", "where": query["where"], "returnCountOnly": "true"}
            if bbox is not None:
                query["geometry"] = ",".join(str(v) for v in bbox)
                query["geometryType"] = "esriGeometryEnvelope"
                query["inSR"] = params.get("bbox_epsg", 4326)
                query["spatialRel"] = "esriSpatialRelIntersects"
        return f"{self.service_url}/query", query

    def fetch(self, manifest: Manifest, **params: Any) -> Payload | None:
        """Fetch, and for a source that pages itself, size the query first.

        A source with :attr:`auto_page` set asks the service how many records match before
        asking for them, and fetches in pages when the answer exceeds one page. The count is a
        cheap request the service answers in a second or two even where a bulk geometry
        request fails, and it is recorded on the manifest like any other fetch. A caller that
        already pages, or asked only for a count, gets the plain behaviour.

        With an as-of date, a count is taken over the records that survive the filter: the
        service's own count includes the features dated after the date, so it would tell the
        run how many there are. It is answered from the features themselves, their dates and
        no geometry, and the pages are recorded on the manifest like any other fetch.
        """
        self._bind_as_of(manifest)
        if self._filters_by_date() and params.get("count_only"):
            rest = {
                key: value
                for key, value in params.items()
                if key
                not in ("count_only", "out_fields", "return_geometry", "offset", "page_size")
            }
            listed = self.fetch_all(
                manifest, out_fields=",".join(self.AS_OF_FIELDS), return_geometry=False, **rest
            )
            if listed is None:
                return None
            kept = len(listed.data.get("features", []))
            return Payload(
                data={"count": kept},
                source=self.name,
                url=self.service_url,
                body_type="json",
                n_records=kept,
                as_of=listed.as_of,
            )
        paging_already = params.get("page_size") is not None or params.get("offset") is not None
        if self.auto_page and not paging_already and not params.get("count_only"):
            sized = super().fetch(manifest, **{**params, "count_only": True})
            count = None
            if sized is not None and isinstance(sized.data, dict):
                count = sized.data.get("count")
            if isinstance(count, int) and count > self.default_page_size:
                manifest.note(
                    f"{self.name}: {count} records match, more than one page; fetched in "
                    f"pages of {self.default_page_size}"
                )
                return self.fetch_all(manifest, page_size=self.default_page_size, **params)
        return super().fetch(manifest, **params)

    def fetch_all(
        self,
        manifest: Manifest,
        *,
        page_size: int = 1000,
        max_pages: int = 100,
        **params: Any,
    ) -> Payload | None:
        """Fetch every matching feature, paging until the service reports no more.

        The single-request path deliberately raises on an overflowing response rather than
        returning a partial layer, because a truncated layer is indistinguishable from a
        complete small one and every downstream number computed from it is quietly wrong.
        This method is what makes that strictness usable.

        ``max_pages`` is a runaway guard. Reaching it is reported rather than passed over:
        silently stopping partway would again produce a partial layer that looks complete.
        """
        # A caller that already names a page size or an offset is asking for this loop, not
        # for a collision with it: its page size becomes the page size, its offset the start.
        # Before this, passing either alongside the loop's own raised "got multiple values for
        # keyword argument 'offset'", and the agent read that as the source refusing paging.
        params = dict(params)
        given_size = params.pop("page_size", None)
        if given_size is not None:
            page_size = max(1, min(int(given_size), 2000))
        start = int(params.pop("offset", 0) or 0)
        collected: list[Any] = []
        merged: dict[str, Any] | None = None
        removed_by_date: dict[str, Any] | None = None
        for page in range(max_pages):
            payload = self.fetch(
                manifest, offset=start + page * page_size, page_size=page_size, **params
            )
            if payload is None:
                return None
            body = payload.data
            if merged is None:
                merged = dict(body)
            collected.extend(body.get("features", []))
            removed_by_date = as_of_filter.combine(removed_by_date, payload.as_of)
            if not payload.has_more:
                break
        else:
            manifest.note(
                f"{self.name} stopped at the {max_pages}-page guard with {len(collected)} "
                "features; the layer is larger than this and the result is partial"
            )
        merged = merged or {"type": "FeatureCollection"}
        merged["features"] = collected
        return Payload(
            data=merged,
            source=self.name,
            url=self.service_url,
            body_type="geojson",
            epsg=self.out_epsg,
            n_records=len(collected),
            as_of=removed_by_date,
        )

    def parse(self, body: Any, **params: Any) -> Payload:
        if params.get("count_only"):
            return Payload(
                data=body,
                source=self.name,
                url=self.service_url,
                body_type="json",
                n_records=body.get("count"),
            )

        features = body.get("features", [])
        overflowed = bool(
            body.get("exceededTransferLimit")
            or body.get("properties", {}).get("exceededTransferLimit")
        )
        if overflowed and params.get("page_size") is None:
            raise AcquisitionError(
                f"{self.name} returned {len(features)} features but the service reports more "
                "match than it returned, so this response is silently truncated. Use fetch_all, "
                "or pass page_size and offset and iterate. Accepting this response would treat "
                "a partial layer as a complete one."
            )
        removed_by_date = None
        if self._filters_by_date():
            # After the overflow check above, which has to see what the service returned.
            features, removed_by_date = as_of_filter.filter_records(
                features,
                lambda feature: [
                    (feature.get("properties") or {}).get(name) for name in self.AS_OF_FIELDS
                ],
                self.as_of,
                fields=self.AS_OF_FIELDS,
            )
            body = {**body, "features": features}
        return Payload(
            data=body,
            has_more=overflowed,
            as_of=removed_by_date,
            source=self.name,
            url=self.service_url,
            body_type="geojson",
            epsg=self.out_epsg,
            n_records=len(features),
        )
