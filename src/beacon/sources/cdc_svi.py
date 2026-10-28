"""CDC/ATSDR Social Vulnerability Index, tract level, from the CDC's public ArcGIS service.

The Social Vulnerability Index (SVI) is produced by ATSDR's Geospatial Research, Analysis and
Services Program from American Community Survey inputs, and ranks every tract and county on
sixteen social factors grouped into four themes plus an overall summary rank. It is a standard
input to a hazard-exposure pipeline because it is the field most emergency planners already use
as shorthand for who is least able to prepare for, respond to, or recover from a hazard, so a
priority set that disagrees with it needs to be able to say why.
"""

from __future__ import annotations

from typing import Any

from beacon.manifest import Manifest
from beacon.sources import svi_vintage, vintages
from beacon.sources.base import ArcGISFeatureSource, Payload
from beacon.sources.registry import register


@register
class SocialVulnerabilityIndex(ArcGISFeatureSource):
    """Overall SVI, tract level, for the 2022 release.

    Backed by layer 2 of the CDC's ``CDC_ATSDR_Social_Vulnerability_Index_2022_USA`` MapServer,
    hosted at ``onemap.cdc.gov``. That service publishes fifteen layers: an overall-SVI layer and
    a matching set of four theme layers, each duplicated at county and tract resolution; layer 2
    is the tract-level overall layer, confirmed live against the service's own layer list rather
    than assumed. The layer carries 162 fields, of which 27 (the ones prefixed ``M_``, for
    example ``M_POV150``) are margin-of-error estimates for the corresponding ``E_`` count
    fields; a percentile or ranking computed from an ``E_`` field without checking its ``M_``
    counterpart is silently treating a sample estimate as exact. ``ArcGISFeatureSource`` requests
    ``outFields=*`` by default, so a normal fetch keeps every MOE field rather than a caller
    having to know to ask for them.

    Filter with a ``where`` clause on ``STCNTY``, the five-digit state-plus-county FIPS code, for
    example ``STCNTY='12086'`` for Miami-Dade. Do not filter on the ``COUNTY`` field: its values
    carry the literal word "County" (for example "Miami-Dade County"), so an equality filter
    built by concatenating a county name from another source will not match unless that suffix is
    reproduced exactly. ``STCNTY`` has no such ambiguity and is what this package uses to join
    against TIGERweb tracts.

    The service returns GeoJSON in EPSG:4326. Its native storage is NAD83 (EPSG:4269); the
    reprojection happens because ``ArcGISFeatureSource`` requests ``outSR=4326``.

    Count-only queries work; see
    :meth:`~beacon.sources.base.ArcGISFeatureSource.expected_body_type` for how.

    **As-of mode.** SVI 2022 was released in May 2024. In a run whose as-of date is earlier, and
    after SVI 2020 was verified available (2022-12-22; an earlier date is refused) (see
    :mod:`beacon.sources.vintages`) this source serves SVI 2020 instead, from the CDC's
    consolidated SVI layer on the same server, with its field names mapped to the standard ones
    above so that ``STCNTY='15003'`` and the ``EPL_``/``RPL_`` fields work unchanged. See
    :mod:`beacon.sources.svi_vintage` for the mapping and its limits, and ``docs/vintages.md``.
    A run with no as-of date, or one on or after the release, is served by the 2022 layer
    exactly as above.
    """

    name = "cdc_svi_tract"
    description = "CDC/ATSDR Social Vulnerability Index, overall summary rank, tract level."
    service_url = (
        "https://onemap.cdc.gov/onemapservices/rest/services/SVI/"
        "CDC_ATSDR_Social_Vulnerability_Index_2022_USA/MapServer/2"
    )
    #: Harris County, TX by ``STCNTY``, count only. A bare count needs no geometry, so this is
    #: the cheapest liveness check the service offers and it confirms the join key at the same
    #: time.
    probe_params = {"where": "STCNTY='48201'", "count_only": True}
    #: Harris County, TX. Do not use ``COUNTY``, per the class docstring above -- its values
    #: carry the literal word "County" and will not match a bare county name.
    COUNTY_FILTER_EXAMPLE = "STCNTY='48201'"

    # -- as-of mode: SVI 2020 --------------------------------------------------------------

    def _bind_as_of(self, manifest: Manifest) -> None:
        """Point the source at the SVI 2020 layer for a run dated before SVI 2022's release.

        ``service_url`` is set on the instance for the length of the run's fetches, so the
        request, the payload's url and paging all agree, and removed again otherwise so the
        class's 2022 layer is what a run without the date uses.
        """
        super()._bind_as_of(manifest)
        if self._serves_2020():
            self.service_url = svi_vintage.CONSOLIDATED_URL
        else:
            self.__dict__.pop("service_url", None)

    def _serves_2020(self) -> bool:
        """Whether this run's date puts it before SVI 2022 (decided by the date alone)."""
        return vintages.svi_uses_2020(self.as_of)

    def build_request(self, **params: Any) -> tuple[str, dict[str, Any]]:
        if self._serves_2020():
            params = svi_vintage.translate_params(params, source=self.name)
        return super().build_request(**params)

    def parse(self, body: Any, **params: Any) -> Payload:
        if self._serves_2020() and not params.get("count_only"):
            body = svi_vintage.reshape_body(body, params.get("out_fields", "*"))
            params = {**params, "out_fields": "*"}
        return super().parse(body, **params)

    def fetch(self, manifest: Manifest, **params: Any) -> Payload | None:
        self._bind_as_of(manifest)
        if self._serves_2020():
            try:
                vintages.release_for(self.name, self.as_of)
            except vintages.VintageError as exc:  # a date before SVI 2020 was available
                vintages.record_failure(
                    manifest, self.name, svi_vintage.CONSOLIDATED_URL, exc, optional=self.optional
                )
                raise
            vintages.note_once(manifest, svi_vintage.note(self.as_of.isoformat()))
            dropped = svi_vintage.dropped_fields(params.get("out_fields"))
            if dropped:
                vintages.note_once(
                    manifest,
                    f"{self.name}: {', '.join(dropped)} requested in out_fields but not "
                    "provided for SVI 2020; left out",
                )
        return super().fetch(manifest, **params)
