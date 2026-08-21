"""Census tract boundaries from the Census Bureau's TIGERweb ArcGIS service.

TIGERweb republishes the same MAF/TIGER geography used to produce the decennial census and the
American Community Survey, kept current between census releases. Because most demographic and
hazard layers in this package are attributed to tracts, this module is usually the first source
a run touches: everything else joins to the tract GEOID this module returns.
"""

from __future__ import annotations

from beacon.sources.base import ArcGISFeatureSource
from beacon.sources.registry import register


@register
class CensusTracts(ArcGISFeatureSource):
    """Current-vintage census tract polygons from TIGERweb.

    Backed by layer 8, named "Census Tracts", of the ``tigerWMS_Current`` MapServer. The layer
    index was confirmed live by requesting the service root with ``?f=json`` and reading the
    returned layer list rather than assumed from documentation, since TIGERweb has reorganized
    its layer numbering across service revisions before. ``tigerWMS_Current`` tracks whatever
    vintage the Census Bureau currently treats as authoritative, so the same run made a year
    apart can return differently numbered tracts if the Bureau has released a new vintage in
    between; a caller that needs a fixed, reproducible vintage should pin to a dated service
    (for example ``tigerWMS_Census2020``) instead of this one.

    The service stores geometry in NAD83 (EPSG:4269) but is asked for ``outSR=4326``, which is
    the ``ArcGISFeatureSource`` default, so what this class returns is genuinely reprojected to
    WGS84, not merely relabelled. Useful fields on this layer include ``GEOID`` (the join key
    used by the Census Bureau's own tabular products, including the ACS and SVI sources in this
    package), ``STATE``, ``COUNTY``, ``TRACT``, and ``NAME``. A national query with no ``where``
    filter will exceed the service's transfer limit before finishing; filter by ``STATE`` or
    ``COUNTY`` FIPS code.

    Count-only queries work; see
    :meth:`~beacon.sources.base.ArcGISFeatureSource.expected_body_type` for how.
    """

    name = "tigerweb_census_tracts"
    description = "Census tract polygons from the Census Bureau's TIGERweb ArcGIS service."
    service_url = (
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/tigerWMS_Current/"
        "MapServer/8"
    )
    #: Harris County, TX, count only. This layer splits state and county into separate fields
    #: rather than the combined ``STCNTY`` the CDC SVI layer uses, so the filter is spelled
    #: differently here for the same geography. Returns 1115, which is the count both the SVI
    #: and FEMA NRI tract layers independently report for this county.
    probe_params = {"where": "STATE='48' AND COUNTY='201'", "count_only": True}
    #: Harris County, TX. Two-digit state FIPS and three-digit county FIPS, split across
    #: separate fields rather than the single combined code other services in this package use.
    COUNTY_FILTER_EXAMPLE = "STATE='48' AND COUNTY='201'"
