"""CDC/ATSDR Social Vulnerability Index, tract level, from the CDC's public ArcGIS service.

The Social Vulnerability Index (SVI) is produced by ATSDR's Geospatial Research, Analysis and
Services Program from American Community Survey inputs, and ranks every tract and county on
sixteen social factors grouped into four themes plus an overall summary rank. It is a standard
input to a hazard-exposure pipeline because it is the field most emergency planners already use
as shorthand for who is least able to prepare for, respond to, or recover from a hazard, so a
priority set that disagrees with it needs to be able to say why.
"""

from __future__ import annotations

from beacon.sources.base import ArcGISFeatureSource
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
