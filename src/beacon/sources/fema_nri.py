"""FEMA National Risk Index, expected annual loss from natural hazards, tract level.

The National Risk Index (NRI) is FEMA's tract-level model of Expected Annual Loss (EAL): the
modelled dollar value of loss a tract is projected to sustain per year from natural hazards,
aggregated across eighteen hazard types and decomposed by building, population and agricultural
exposure. It is the physical economic-loss half of the trade-off BEACON is built to weigh
against social marginalization; CDC/ATSDR SVI already supplies the marginalization side, and
it is the live economic layer set against vulnerability. EAL is a
modelled quantity, not an observed or insured loss, so its vintage and limitations matter as much
as its numbers. Both are documented on the class below, instead of leaving a caller to discover
them by surprise.
"""

from __future__ import annotations

from typing import Any, ClassVar

from beacon.manifest import Manifest
from beacon.sources import nri_archive, vintages
from beacon.sources.base import ArcGISFeatureSource, Payload
from beacon.sources.registry import register


@register
class ExpectedAnnualLoss(ArcGISFeatureSource):
    """FEMA National Risk Index, tract level, December 2025 release (data version 1.20.0).

    Backed by the only layer in the ``National_Risk_Index_Census_Tracts`` hosted FeatureServer,
    an ArcGIS Online item (id ``9da4eeb936544335a6db0cd7a8448a51``, owner
    ``FEMA_NationalRiskIndex``, public access) confirmed live rather than assumed: the service
    root's own layer list names exactly one layer, id 0, ``NRI_CensusTracts_Prod``, a tract-level
    polygon layer. The item's own description, read live from the ArcGIS Online item metadata,
    states "National Risk Index Data Version: December 2025 (1.20.0)"; that string is the vintage
    of the model, not a guess from documentation.

    **Expected Annual Loss fields, in dollars.** ``EAL_VALT`` is the composite total, expected
    annual loss summed across all eighteen hazards. A live check of one Harris County tract
    confirmed ``EAL_VALT`` equals the sum of its four components to within floating-point
    rounding: ``EAL_VALB`` (building value component), ``EAL_VALP`` (population component, the
    raw fatality-based term, which was a few cents on the tract checked), ``EAL_VALPE``
    (population equivalence, FEMA's monetized non-fatal-consequence term, which carried nearly
    all of the population component on that tract) and ``EAL_VALA`` (agriculture value
    component). Each of the eighteen hazards repeats the same decomposition under its own
    prefix, for example ``HRCN_EALT`` (hurricane, total) or ``WFIR_EALT`` (wildfire, total); the
    full prefix set, confirmed live from the layer's field list, is ``AVLN`` (avalanche),
    ``CFLD`` (coastal flooding), ``CWAV`` (cold wave), ``DRGT`` (drought), ``ERQK`` (earthquake),
    ``HAIL``, ``HWAV`` (heat wave), ``HRCN`` (hurricane), ``ISTM`` (ice storm), ``IFLD``
    (inland/riverine flooding), ``LNDS`` (landslide), ``LTNG`` (lightning), ``SWND`` (strong
    wind), ``TRND`` (tornado), ``TSUN`` (tsunami), ``VLCN`` (volcanic activity), ``WFIR``
    (wildfire) and ``WNTW`` (winter weather). ``EAL_SCORE`` (0-100 normalized score),
    ``EAL_RATNG`` (a categorical label, for example "Relatively High" or "Relatively Moderate")
    and ``EAL_SPCTL`` (state percentile) are derived from the dollar total but are not themselves
    dollar figures; do not average or sum them as if they were.

    **Community Resilience is a separate recovery-capacity reading.** ``RESL_SCORE`` is FEMA's
    0--100 normalized Community Resilience score; higher values indicate stronger baseline
    capacity to withstand and recover from disruption. FEMA derives it from a modified Baseline
    Resilience Indicators for Communities measure at **county level**, then assigns the same
    parent-county value to every tract. It is therefore useful for cross-county comparisons but
    cannot rank tracts within one county. ``RESL_VALUE`` is the underlying value,
    ``RESL_RATNG`` the categorical rating, and ``RESL_SPCTL`` the state percentile. Fetch
    ``RESL_SCORE`` only when the recorded recovery reading calls for it, keep it separate from
    the loss axis, record the NRI version, and label it as baseline capacity rather than an
    observed post-disaster recovery outcome. FEMA documents the construction in section 4.2.2
    of the NRI technical documentation:
    https://www.fema.gov/sites/default/files/documents/fema_national-risk-index_technical-documentation.pdf

    **What EAL is not.** ``RISK_VALUE`` and ``RISK_SCORE`` look adjacent but are a different,
    already-blended quantity. The item's own live description states that the Risk Index is
    built from "Expected Annual Loss due to natural hazards, Social Vulnerability, and Community
    Resilience" together, and a live single-tract check found ``RISK_VALUE`` (4,745,818)
    different from ``EAL_VALT`` (5,072,359) for the same tract. The exact combination formula was
    not verified live (FEMA's technical documentation was unreachable during verification, see
    below), so treat that difference only as evidence that ``RISK_VALUE`` is a distinct quantity
    from EAL, not as something derivable from EAL alone. For a pipeline whose purpose is to weigh
    physical loss against social marginalization as two separate axes, ``RISK_VALUE`` must not be
    used as the loss axis: it already has a marginalization term folded in, and using it would
    collapse the exact distinction the analysis exists to keep separate. Use the ``EAL_*`` fields
    only.

    **Identifiers.** ``TRACTFIPS`` is the eleven-digit tract GEOID (two-digit state, three-digit
    county, six-digit tract; confirmed live as ``'48201100001'`` for a Harris County tract).
    ``STCOFIPS`` is the five-digit state-plus-county FIPS code, for example ``STCOFIPS='48201'``
    for Harris County, TX, the same filtering convention ``cdc_svi.py`` uses for CDC SVI's
    ``STCNTY``. Unlike CDC SVI's ``COUNTY`` field, this layer's ``COUNTY`` holds a bare name
    (confirmed live: ``'Harris'``, not ``'Harris County'``), so an equality filter built from a
    county name elsewhere in this package does not need a suffix stripped first here.

    **Vintage, and what is not confirmed.** ``POPULATION`` is aliased "Population (2020)" in the
    service's own field metadata, and the tract geography is 2020 Census vintage: a live count of
    this layer's Harris County tracts (1,115) exactly matched an independent live count from the
    Census Bureau's TIGERweb ``tigerWMS_Census2020`` service for the same county. The dollar-year
    of the underlying building-value and loss estimates is not stated anywhere in the live
    service metadata, and FEMA's technical documentation could not be reached to confirm it
    during verification: ``fema.gov`` returned an Akamai "Access Denied" page to every request
    tried, on every path, regardless of user agent. Treat EAL as nominal at the December 2025
    vintage rather than assuming a specific constant-dollar base year; a caller that needs the
    exact base year should confirm it from FEMA's technical documentation directly before using
    EAL in any calculation sensitive to inflation.

    **Known caveats, from FEMA's own terms of use** (read live from the ArcGIS Online item's
    license text): the data is "meant for planning purposes only," built "for broad nationwide
    comparisons," and is explicitly "not a substitute for localized risk assessment analysis." It
    is a model, not measured ground truth: eighteen hazard models of very different maturity and
    input quality are combined into one figure, so a tract's EAL reflects the coverage and
    resolution of the weakest hazard model contributing to it as much as the tract's real
    exposure. FEMA also asks that any use cite the dataset name, version and access date.

    **As-of mode.** The live service holds only the newest version. In a run with an as-of date
    (see :mod:`beacon.sources.vintages`) dated on or before 2025-12-20, the date v1.20.0 was
    verified available by (its first publication date is not established), this
    source serves v1.19.0 (March 2023) from a local copy of FEMA's own download, named by the
    ``BEACON_NRI_ARCHIVE_V119`` environment variable, and never calls the live service; with no
    file it fails with an error instead of serving a newer version. See
    :mod:`beacon.sources.nri_archive` for the file, the supported ``where`` clauses and how
    geometry is provided, and ``docs/vintages.md``. A run with no as-of date, or one on or after
    that date, is served by the live layer exactly as above.

    **Count-only queries work.** ``ArcGISFeatureSource.expected_body_type`` resolves the expected
    body type per call, returning ``"json"`` when ``count_only=True`` instead of trusting the
    class-level ``expects="geojson"``, so a count-only call validates correctly and succeeds
    through ``fetch()``. Confirmed live and directly for this class: a count-only fetch on
    ``STCOFIPS='48201'`` returned ``{"count": 1115}`` with no error.

    The service returns GeoJSON in EPSG:4326. Its default output, confirmed live when ``outSR``
    is left unset, is Web Mercator (Esri WKID 102100, EPSG:3857); the reprojection to 4326 happens
    because ``ArcGISFeatureSource`` requests ``outSR=4326``. The layer's ``maxRecordCount`` is
    2000; Harris County's 1,115 tracts fit in a single unpaged request, but a query spanning a
    larger state should page with ``offset`` and ``page_size`` rather than trust an unpaged
    response is complete.
    """

    name = "fema_nri_tract"
    description = "FEMA National Risk Index, expected annual loss from natural hazards, tract."
    service_url = (
        "https://services.arcgis.com/XG15cJAlne2vxtgt/arcgis/rest/services/"
        "National_Risk_Index_Census_Tracts/FeatureServer/0"
    )
    probe_params: ClassVar[dict[str, object]] = {
        "where": "STCOFIPS='48201'",
        "count_only": True,
    }
    #: Harris County, TX. Same field and value as ``probe_params`` above, since ``STCOFIPS``
    #: is both this layer's liveness-probe filter and its documented county join key.
    COUNTY_FILTER_EXAMPLE = "STCOFIPS='48201'"

    def fetch(self, manifest: Manifest, **params: Any) -> Payload | None:
        """Fetch from the live layer, or from the v1.19.0 archive when the as-of date requires it.

        The archive path answers every call itself (a count, a page, a whole county) in the live
        payload's shape and does not reach ``Source.fetch``, so no request to the live service
        can be made on it. Every other run takes the path it always did.
        """
        self._bind_as_of(manifest)
        if vintages.uses_archive(self.name, self.as_of):
            return nri_archive.serve(self, manifest, self.as_of, **params)
        if self.as_of is not None:
            caveat = vintages.describe_nri_live_caveat(self.as_of)
            if caveat:
                vintages.note_once(manifest, caveat)
        return super().fetch(manifest, **params)
