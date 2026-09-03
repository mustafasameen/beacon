"""Critical infrastructure point facilities from FEMA's public ArcGIS service.

This is the facility-unit counterpart to the tract-unit sources. A request about hospitals,
schools, shelters or fire stations is asking to score the facilities themselves, and scoring a
facility spatially needs its coordinates; the roster previously held exactly one facility source
(``cms_hospitals``), which publishes addresses and no geometry, so a facility-unit analysis had
nowhere to get points from and could not be done at all.
"""

from __future__ import annotations

from typing import Any, ClassVar

from beacon.sources.base import ArcGISFeatureSource
from beacon.sources.registry import register


#: Layer index per facility class, read from the service's own layer list rather than
#: assumed: the service publishes them in an order that does not follow any obvious
#: grouping (shelters at 0, hospitals at 10), so the indices are confirmed, not guessed.
_LAYERS: dict[str, int] = {
    "shelters": 0,
    "public_schools": 1,
    "private_schools": 2,
    "colleges": 3,
    "cellular_towers": 4,
    "power_plants": 5,
    "dam_lines": 6,
    "state_government_buildings": 7,
    "wastewater_treatment_plants": 8,
    "nursing_homes": 9,
    "hospitals": 10,
    "law_enforcement": 11,
    "fire_stations": 12,
    "emergency_operations_centers": 13,
    "ems_stations": 14,
}

#: How each layer can be scoped, from that layer's own field list. Querying a field a
#: layer does not have returns HTTP 400 with an empty ``message`` and the real cause
#: buried in ``details``, so guessing here costs a failed fetch the agent must diagnose.
_SCOPED_BY: dict[str, str] = {
    "shelters": "COUNTY+STATE",
    "public_schools": "COUNTYFIPS",
    "private_schools": "COUNTYFIPS",
    "colleges": "COUNTYFIPS",
    "cellular_towers": "bbox",
    "power_plants": "STATE",
    "dam_lines": "COUNTY+STATE",
    "state_government_buildings": "COUNTY+STATE",
    "wastewater_treatment_plants": "bbox",
    "nursing_homes": "COUNTY+STATE",
    "hospitals": "COUNTYFIPS",
    "law_enforcement": "COUNTY+STATE",
    "fire_stations": "COUNTY+STATE",
    "emergency_operations_centers": "COUNTY+STATE",
    "ems_stations": "COUNTY+STATE",
}


@register
class CriticalFacilities(ArcGISFeatureSource):
    """Point locations for fifteen classes of critical facility, one service, one layer each.

    Registered as a single parameterised source rather than as fifteen near-identical classes:
    which facility a request is about is a property of the request, not of the code, and a
    roster with a ``hospitals`` source in it invites the next request about schools to be
    answered with a hospital analysis. ``facility`` selects the layer and has no default, since
    every default here would be a guess about the task.

    **The scoping key is not the same on every layer**, and assuming it is produces a 400 with
    an unhelpful body. Only four layers (the three school layers and hospitals) carry
    ``COUNTYFIPS``; most carry ``COUNTY`` and ``STATE`` name strings instead; ``power_plants``
    carries ``STATE`` alone; ``cellular_towers`` and ``wastewater_treatment_plants`` carry no
    administrative field at all and can only be scoped by bounding box. ``SCOPED_BY`` records
    which applies to each class, checked against every layer's own field list rather than
    generalised from one -- this docstring previously claimed all fifteen carried
    ``COUNTYFIPS``, which was true of the layer it had been tested against and false of eleven
    others.

    ``LATITUDE`` and ``LONGITUDE`` are published as attributes as well as geometry, so a caller
    can join on coordinates without unpacking the geometry column.

    Vintage, stated because it constrains what may be claimed from it: the service is published
    as a static 2019 package, and each record carries its own ``SOURCE_DATE`` and ``VAL_DATE``.
    It is fetched live from the service on every run like every other source here, but it is a
    2019 snapshot of the facility inventory, not a current-as-of-today feed. A facility opened
    or closed since then will be wrong, and an analysis whose conclusion turns on one specific
    facility's presence should check that facility against a current source.

    ``BEDS`` on the hospital layer is a capacity attribute and is the usual reason to prefer this
    over a plain facility count: fifteen exposed hospitals with nine beds each is a different
    finding from one exposed hospital with four hundred.

    **Count fields use negative sentinels for "unknown", and they must be filtered before any
    arithmetic.** ``ENROLLMENT`` on the public-school layer carries ``-1`` and ``-2`` for records
    where the count was not reported -- 6 of 97 rows in Butte County, CA, confirmed live -- and
    ``BEDS`` follows the same convention. Multiplying a hazard score by one of these produces a
    *negative* risk that sorts to the bottom: a Butte County run ranked ``PARADISE ADULT``, which
    sits in the tract with the eleventh-highest wildfire frequency in the county, at 115 of 115.
    Treat any negative count as missing -- ``NaN``, never zero, and never a multiplier -- and say
    how many were dropped. Zero is a real enrolment; ``-1`` is the absence of a measurement.
    """

    name = "fema_critical_facilities"
    description = "Critical infrastructure point facilities (hospitals, schools, shelters, more)."

    LAYERS: ClassVar[dict[str, int]] = _LAYERS

    #: How each layer can be scoped, from that layer's own field list. Querying a field a layer
    #: does not have returns HTTP 400 with an empty ``message`` and the real cause buried in
    #: ``details``, so the cost of guessing here is a failed fetch the agent has to diagnose.
    SCOPED_BY: ClassVar[dict[str, str]] = _SCOPED_BY

    #: A worked ``where`` clause per scoping style, Harris County, TX in each case.
    SCOPE_EXAMPLES: ClassVar[dict[str, str]] = {
        "COUNTYFIPS": "COUNTYFIPS = '48201'",
        "COUNTY+STATE": "COUNTY = 'HARRIS' AND STATE = 'TX'",
        "STATE": "STATE = 'TX'",
        "bbox": "no administrative field on this layer -- pass bbox=(-95.97, 29.50, -94.91, 30.17)",
    }

    _BASE = (
        "https://services.arcgis.com/XG15cJAlne2vxtgt/arcgis/rest/services/"
        "Critical_Infrastructure_Map_Service/FeatureServer"
    )
    service_url = f"{_BASE}/10"

    PARAMETERS: ClassVar[dict[str, str]] = {
        **ArcGISFeatureSource.PARAMETERS,
        "facility": (
            "Which class of facility to fetch. Required, with no default. Count fields "
            "(ENROLLMENT, BEDS) use -1 and -2 for 'not reported' -- filter them out before any "
            "arithmetic, or a hazard score multiplied by one becomes negative risk. Each class "
            "names the "
            "field it can be scoped by, which is NOT the same on every layer: "
            + "; ".join(f"{k} ({_SCOPED_BY[k]})" for k in sorted(_LAYERS))
            + "."
        ),
        "where": (
            "SQL filter in this service's own field names. Which field to scope by depends on "
            "the facility class -- see the 'facility' entry above, and SCOPE_EXAMPLES for a "
            "worked clause per style. Defaults to 1=1, which is every facility nationwide."
        ),
        "bbox": "Bounding box (minx, miny, maxx, maxy) in EPSG:4326 to intersect.",
        "bbox_epsg": "EPSG code the bbox is given in (default 4326).",
        "out_fields": "Comma-separated fields to return (default '*').",
        "return_geometry": "Whether to return geometry (default true).",
        "offset": "Row offset, to page a layer past its transfer limit.",
        "page_size": "Rows per page, to page a layer past its transfer limit.",
        "count_only": "Ask how many features match without fetching them.",
    }

    #: Harris County, TX, on a COUNTYFIPS layer. Layers scoped by COUNTY+STATE, by STATE alone,
    #: or by bounding box need a different clause -- see ``SCOPE_EXAMPLES``.
    COUNTY_FILTER_EXAMPLE = "COUNTYFIPS = '48201'  (hospitals and schools; other layers differ)"

    probe_params: ClassVar[dict[str, Any]] = {
        "facility": "hospitals",
        "where": "COUNTYFIPS = '48201'",
        "count_only": True,
    }

    def build_request(self, **params: Any) -> tuple[str, dict[str, Any]]:
        """Point the base class's query builder at the layer this facility class lives on.

        Raises on an unknown or missing ``facility`` rather than falling back to a default one:
        silently answering a question about schools with hospital records would produce a
        plausible ranking of the wrong things, which is worse than a refusal.
        """
        facility = params.pop("facility", None)
        if facility is None:
            raise ValueError(
                f"{self.name}: 'facility' is required and has no default -- which facility class "
                f"a request is about cannot be inferred. One of: {', '.join(sorted(self.LAYERS))}."
            )
        if facility not in self.LAYERS:
            raise ValueError(
                f"{self.name}: unknown facility {facility!r}. "
                f"One of: {', '.join(sorted(self.LAYERS))}."
            )
        url, query = super().build_request(**params)
        return f"{self._BASE}/{self.LAYERS[facility]}/query", query
