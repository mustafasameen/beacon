"""Data sources.

Every source is a small self-contained module implementing :class:`~beacon.sources.base.Source`.
Adding a hazard, a demographic layer or an infrastructure layer means adding one module here and
registering it; no other part of the pipeline changes.

Sources fetch live at run time. A cached copy is a fallback for when a live endpoint fails, never
the primary path.
"""

from beacon.sources.base import ArcGISFeatureSource, Payload, Source
from beacon.sources.registry import get, register, registered

# Each import below is for its side effect: the module's @register-decorated class adds itself
# to the registry on import. Nothing here is otherwise referenced, so linters that flag unused
# imports need the noqa; removing an import silently un-registers that source.
from beacon.sources.cdc_svi import SocialVulnerabilityIndex  # noqa: E402, F401
from beacon.sources.census_acs import AmericanCommunitySurvey  # noqa: E402, F401
from beacon.sources.cms_hospitals import Hospitals  # noqa: E402, F401
from beacon.sources.fema_nfhl import FloodHazardZones  # noqa: E402, F401
from beacon.sources.fema_nri import ExpectedAnnualLoss  # noqa: E402, F401
from beacon.sources.nhc_storms import ActiveStorms  # noqa: E402, F401
from beacon.sources.nifc_fires import FirePerimeters  # noqa: E402, F401
from beacon.sources.fema_critical_facilities import (  # noqa: E402, F401
    CriticalFacilities,
)
from beacon.sources.tigerweb import CensusTracts  # noqa: E402, F401
from beacon.sources.tigerweb_roads import Roads  # noqa: E402, F401
from beacon.sources.usgs_earthquakes import EarthquakeCatalog  # noqa: E402, F401
from beacon.sources.usgs_elevation import Elevation, RasterElevation  # noqa: E402, F401

__all__ = ["ArcGISFeatureSource", "Payload", "Source", "get", "register", "registered"]
