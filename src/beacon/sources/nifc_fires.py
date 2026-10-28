"""Current wildfire perimeters from the National Interagency Fire Center's WFIGS service.

WFIGS (Wildland Fire Interagency Geospatial Services) is the shared perimeter dataset the United
States wildland fire agencies publish from, making it the closest thing to a single authoritative
source for where a fire has actually burned so far during an active incident, as opposed to a
predicted spread model or a point marking an incident's origin.
"""

from __future__ import annotations

from typing import Any

from beacon.manifest import Manifest
from beacon.sources import vintages
from beacon.sources.base import ArcGISFeatureSource, Payload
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

    **As-of mode: refused.** In a run with an as-of date (see :mod:`beacon.sources.as_of`) this
    source raises instead of answering. The service holds only the current perimeter of each fire,
    so a fire discovered before the date comes back with the perimeter, acreage and containment it
    has now, which can describe the fire after the date; filtering fires by their discovery date
    does not make a perimeter one that existed before it. The earlier filter by discovery date was
    removed for that reason. A run with no as-of date is unchanged. See ``docs/as_of.md``.
    """

    name = "nifc_wfigs_fire_perimeters"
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

    def fetch(self, manifest: Manifest, **params: Any) -> Payload | None:
        """Fetch the current perimeters, or refuse when the run has an as-of date.

        The refusal is recorded on the manifest as a failed fetch of this source and raised as a
        :class:`~beacon.sources.vintages.VintageError`; nothing is asked of the service.
        """
        self._bind_as_of(manifest)
        if self.as_of is not None:
            refusal = vintages.VintageError(
                f"{self.name}: refused for a run with as_of {self.as_of.isoformat()}. This "
                "service holds only the current perimeter of each fire, so a fire discovered "
                "before the date comes back with the perimeter, acreage and containment it has "
                "now, which can describe the fire after the date. There is no earlier state to "
                "serve and a filter on the discovery date cannot make one; this source is not "
                "available in as-of mode."
            )
            vintages.record_failure(manifest, self.name, self.service_url, refusal,
                                    optional=self.optional)
            raise refusal
        return super().fetch(manifest, **params)
