"""Current wildfire perimeters from the National Interagency Fire Center's WFIGS service.

WFIGS (Wildland Fire Interagency Geospatial Services) is the shared perimeter dataset the United
States wildland fire agencies publish from, making it the closest thing to a single authoritative
source for where a fire has actually burned so far during an active incident, as opposed to a
predicted spread model or a point marking an incident's origin.
"""

from __future__ import annotations

from beacon.sources.base import ArcGISFeatureSource
from beacon.sources.registry import register


@register
class FirePerimeters(ArcGISFeatureSource):
    """Current interagency wildfire perimeter polygons from NIFC WFIGS.

    Backed by layer 0, named "Perimeters", of the ``WFIGS_Interagency_Perimeters_Current``
    FeatureServer, confirmed live against the service root rather than assumed. "Current"
    describes the service, not a query filter: it is a live view that the source agencies update
    as incidents progress and drop as incidents close, cached for at most five minutes at the
    server, rather than a fixed historical snapshot. A perimeter that was here yesterday can be
    gone today because the incident was declared out, not because of any error in this class. A
    caller that wants closed or historical incidents needs NIFC's separate historical perimeters
    service, which this class does not query.

    The service returns GeoJSON in EPSG:4326, per the ``ArcGISFeatureSource`` default.

    Count-only queries work; see
    :meth:`~beacon.sources.base.ArcGISFeatureSource.expected_body_type` for how.

    **As-of mode.** In a run with an as-of date (see :mod:`beacon.sources.as_of`) only the
    perimeters of fires discovered strictly before that date are returned, by
    ``attr_FireDiscoveryDateTime`` and, where a perimeter has none, ``poly_CreateDate`` (a
    perimeter cannot be drawn before its fire exists, so a creation date before the cutoff puts
    the fire before it too). A perimeter with neither is removed. A count-only query is answered
    over the perimeters that remain. What the filter does not touch is the perimeter's own
    content: a fire that began before the date is returned with its current acreage and shape,
    which describe it at the service's last update. See ``docs/as_of.md``.
    """

    name = "nifc_wfigs_fire_perimeters"
    as_of_filtered = True
    AS_OF_FIELDS = ("attr_FireDiscoveryDateTime", "poly_CreateDate")
    #: Current fire perimeters, which the source agencies update as incidents progress
    #: and drop as incidents close. A perimeter reused from yesterday can describe a fire
    #: that is already out, which is a wrong answer rather than a cheap one.
    cacheable: bool = False
    description = "Current wildfire perimeter polygons from NIFC's WFIGS interagency service."
    service_url = (
        "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
        "WFIGS_Interagency_Perimeters_Current/FeatureServer/0"
    )
    #: Harris County, TX by point of origin, count only. A count of zero is an expected and
    #: valid answer here: it means no fire currently has its origin in that county, not that
    #: the service is down. Treating zero as a failure would make this probe flap with the
    #: fire season.
    probe_params = {"where": "attr_POOFips='48201'", "count_only": True}
    #: Harris County, TX, by the fire's point-of-origin FIPS code -- the only county-shaped
    #: field this layer exposes. This scopes by where a fire started, not by which county its
    #: (possibly much larger) current perimeter now overlaps; a fire that ignited elsewhere and
    #: burned into the county of interest will not match.
    COUNTY_FILTER_EXAMPLE = "attr_POOFips='48201'"
