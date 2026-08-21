"""Elevation from the USGS 3D Elevation Program (3DEP): a single point and a raster grid.

3DEP is the USGS's national elevation dataset, built from lidar and other high-resolution
sources. Two sources live in this module because they answer two different questions from the
same underlying data. :class:`Elevation` uses the Elevation Point Query Service (EPQS): given a
longitude and latitude, it returns the single best-available elevation at that point, which is
what a pipeline needs when it wants to know how high one exact site sits. :class:`RasterElevation`
uses the bare-earth DEM ImageServer's ``exportImage`` operation instead, fetching a gridded
surface over a bounding box, which is what a pipeline needs when it must score every polygon in a
county rather than one address; see :mod:`beacon.spatial.zonal` for reducing that grid onto
polygons.
"""

from __future__ import annotations

from typing import Any, ClassVar

from rasterio.io import MemoryFile

from beacon.errors import AcquisitionError
from beacon.sources.base import BodyType, Payload, Source
from beacon.sources.registry import register

_EPQS_URL = "https://epqs.nationalmap.gov/v1/json"

#: The bare-earth DEM ImageServer behind the point-query service above. It is live and supports
#: an ``identify`` operation, but its native spatial reference is Web Mercator (wkid 102100,
#: EPSG:3857), so a caller-supplied EPSG:4326 point would need reprojecting before the request,
#: and the returned pixel value's relationship to the point-query value has not been checked.
#: See :meth:`Elevation.identify_raster`. :class:`RasterElevation` below uses this same service's
#: ``exportImage`` operation instead of ``identify``, which is a different, already-verified path.
RASTER_IMAGE_SERVER_URL = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
)

#: Confirmed live against ``RASTER_IMAGE_SERVER_URL + "?f=json"`` on 2026-08-19: the service's
#: own ``maxImageWidth``/``maxImageHeight`` are both 8000 pixels. A request past this cap is
#: rejected by the service itself, not merely slow, so :class:`RasterElevation` checks the same
#: limit before sending a request rather than spending a round trip to learn that.
_MAX_EXPORT_PIXELS = 8000

#: A sentinel well outside the service's documented elevation range (its root response reports
#: ``minValues``/``maxValues`` of roughly -60 to 3922 meters), passed explicitly on every export
#: request. Confirmed live that omitting ``noData`` leaves the returned GeoTIFF's nodata tag
#: completely unset (``dataset.nodata is None``) even though pixels outside data coverage can
#: still appear in the response, which would leave zonal statistics no reliable way to exclude
#: them from a mean.
_EXPORT_NODATA = -9999.0


@register
class Elevation(Source):
    """Single-point elevation from the USGS 3DEP Elevation Point Query Service.

    ``build_request`` takes ``lon`` and ``lat`` in decimal degrees (EPSG:4326) and an optional
    ``units`` of ``"Meters"`` (the default) or ``"Feet"``. The response is a small JSON object;
    the elevation value itself arrives as ``body["value"]``, a numeric string, which ``parse``
    checks is present and convertible to ``float`` before returning it. A body that parses as
    JSON but has silently changed shape slips past the base class's own body-type check.

    Known quirk: querying a point with no coverage, for example open ocean, does not return an
    HTTP error. It returns HTTP 200 with a ``Content-Type`` of ``application/json`` whose body is
    a plain-text GDAL error ("Call failed. [Failed cloud operation: Open, Path: ...]"), which is
    not valid JSON. The base class's JSON-decode check catches this and raises
    :class:`~beacon.errors.AcquisitionError`, so the failure does surface, but as a generic "body
    is not JSON" error rather than a specific "no elevation coverage here" one; a caller that
    needs to tell the two apart should check whether the query point is over open ocean before
    treating a failure here as a service outage.

    Gridded raster access to 3DEP is provided separately by :class:`RasterElevation` in this
    same module, which fetches a bounding-box GeoTIFF via the ImageServer's ``exportImage``
    operation rather than sampling one pixel through ``identify``. :meth:`identify_raster` below
    remains unimplemented; it would be a third, narrower option (one pixel value via a dedicated
    operation) that nothing in this package currently needs.
    """

    name = "usgs_3dep_elevation"
    description = "Single-point elevation from the USGS 3DEP Elevation Point Query Service."
    expects = "json"
    #: Houston, TX. A single point query is already the cheapest possible request this source
    #: can make.
    probe_params = {"lon": -95.37, "lat": 29.76}

    #: What build_request actually reads from **params. Declared for the same reason as
    #: beacon/sources/cms_hospitals.py::Hospitals.PARAMETERS: without this, describe_source
    #: falls back to introspecting fetch's signature, whose only named parameter is
    #: 'manifest', and an agent choosing how to scope a query gets told nothing truthful about
    #: what this source actually accepts.
    PARAMETERS: ClassVar[dict[str, str]] = {
        "lon": (
            "Longitude in decimal degrees (EPSG:4326) of the point to query. Required -- "
            "build_request raises ValueError without both this and 'lat'; there is no "
            "default point."
        ),
        "lat": (
            "Latitude in decimal degrees (EPSG:4326) of the point to query. Required -- "
            "build_request raises ValueError without both this and 'lon'."
        ),
        "units": (
            "Elevation unit for the returned value, 'Meters' or 'Feet'. Defaults to "
            "'Meters'."
        ),
    }

    #: No county filter exists, and none applies -- this is a single-point query, not a
    #: record set that a WHERE clause or bbox could narrow. To scope a result to a county,
    #: choose a lon/lat that falls inside it (for example a tract centroid or a geocoded
    #: address), or use RasterElevation below for a bbox-scoped surface over the whole county.
    COUNTY_FILTER_EXAMPLE: str | None = None

    def build_request(self, **params: Any) -> tuple[str, dict[str, Any]]:
        if "lon" not in params or "lat" not in params:
            raise ValueError("Elevation.build_request requires 'lon' and 'lat' in decimal degrees")
        query = {
            "x": params["lon"],
            "y": params["lat"],
            "units": params.get("units", "Meters"),
            "wkid": 4326,
            "includeDate": "false",
        }
        return _EPQS_URL, query

    def parse(self, body: Any, **params: Any) -> Payload:
        if not isinstance(body, dict) or "value" not in body:
            raise AcquisitionError(
                f"{self.name} returned a JSON body with no 'value' member: {body!r}"
            )
        try:
            float(body["value"])
        except (TypeError, ValueError) as exc:
            raise AcquisitionError(
                f"{self.name} returned a 'value' that is not numeric: {body['value']!r}"
            ) from exc
        return Payload(
            data=body,
            source=self.name,
            url=_EPQS_URL,
            body_type="json",
            epsg=4326,
            n_records=1,
        )

    def identify_raster(self, lon: float, lat: float) -> Any:
        """Not implemented.

        The 3DEP bare-earth DEM ImageServer at :data:`RASTER_IMAGE_SERVER_URL` is live and
        supports an ``identify`` operation that returns a pixel value at a point, which would let
        a caller sample the raster directly instead of going through the point-query service used
        by :meth:`build_request`. It has not been wired up here because its native spatial
        reference is Web Mercator (EPSG:3857), so a caller-supplied EPSG:4326 point needs
        reprojecting before the request, and because the pixel value it returns has not been
        checked against the EPQS value above closely enough to trust silently. Raising here is
        preferable to returning a number computed under an assumption nobody has verified.
        """
        raise NotImplementedError(
            "Elevation.identify_raster is not implemented. The live ImageServer is at "
            f"{RASTER_IMAGE_SERVER_URL} (EPSG:3857, wkid 102100); use the EPQS point query "
            "performed by fetch() instead."
        )


@register
class RasterElevation(Source):
    """Gridded elevation from the USGS 3DEP bare-earth DEM ImageServer.

    Where :class:`Elevation` answers "how high is this one point," this class answers "what does
    the elevation surface look like across this bounding box," which is what a pipeline needs
    when it must score every polygon in a county rather than one address; see
    :mod:`beacon.spatial.zonal` for reducing the returned grid onto polygons.

    **Facts confirmed live**, against ``RASTER_IMAGE_SERVER_URL + "?f=json"`` and against a real
    ``exportImage`` call, before any of this class was written, rather than assumed from
    documentation that could be stale:

    * The service's native spatial reference is EPSG:3857 (Web Mercator, Esri wkid 102100),
      reported in the root response's ``spatialReference`` and ``extent`` members. Every
      ``exportImage`` response's own ``extent.spatialReference`` reports the same thing
      regardless of the spatial reference the request's ``bbox`` was given in: the service does
      not reproject to match the request unless an ``imageSR`` parameter is explicitly supplied,
      which this class does not do. ``parse`` still reads the EPSG out of the returned GeoTIFF
      itself rather than hard-coding 3857, in case that ever changes.
    * ``format=tiff`` produces a response with ``Content-Type: image/tiff`` that ``rasterio``
      opens as a single-band ``float32`` GeoTIFF. An unrecognized ``format`` value is not
      rejected by the service; it silently substitutes a JPEG instead of erroring, which is a
      worse failure mode than a clear rejection, so ``format`` is hard-coded here rather than
      exposed as a parameter a caller could mistype into a silent wrong answer.
    * The root response's ``pixelSizeX``/``pixelSizeY`` are both approximately 1.0, i.e. the
      native mosaic resolution is on the order of a meter (in Web Mercator units, so true ground
      distance shrinks with latitude). The same response gives hard caps this class enforces
      before sending a request: ``maxImageWidth`` and ``maxImageHeight`` are both 8000 pixels
      (:data:`_MAX_EXPORT_PIXELS`), and ``maxDownloadSizeLimit`` is 2048 (MB).
    * Requesting without an explicit ``noData`` value leaves the returned GeoTIFF's nodata tag
      unset even though pixels outside data coverage still exist in the response, leaving a
      caller with no reliable way to exclude them. Every request here therefore passes an
      explicit ``noData`` sentinel (:data:`_EXPORT_NODATA`), chosen well outside the service's
      documented elevation range of roughly -60 to 3922 meters.

    **Request-size guard.** ``exportImage`` takes ``size`` (pixel width and height), which this
    class exposes as required ``width``/``height`` keyword arguments with no default. Harris
    County is roughly 110 km by 70 km; at the service's ~1 m native pixel size that is on the
    order of several billion pixels, which the service's own 8000x8000 cap would reject outright,
    and which would materialize a multi-gigabyte local array even if it did not, for what zonal
    statistics over 1,115 census tracts does not need. Forcing the caller to choose
    ``width``/``height`` explicitly, checked here against the service's own cap before the
    request is sent, makes that tradeoff a decision instead of a silent default: fewer pixels
    means a faster, smaller download and coarser per-tract statistics (a small tract can end up
    covered by only a few pixels, or none; :func:`beacon.spatial.zonal.zonal_stats` reports that
    case as ``nan`` rather than a misleading 0.0), while more pixels means a
    slower request more likely to be truncated, throttled or rejected outright. A resolution in
    the tens of meters -- roughly a few hundred to ~2000 pixels per side for a county-sized
    extent -- is usually the right tradeoff: fine enough that most tracts get several pixels,
    coarse enough to finish in a few seconds and stay far under the service's own caps.

    ``fetch`` takes ``bbox`` (an ``(xmin, ymin, xmax, ymax)`` tuple, required), ``bbox_epsg``
    (default 4326), and ``width``/``height`` in pixels (required unless ``metadata_only`` is
    set). ``metadata_only=True`` switches the request to ``f=json``, which returns the export's
    ``href``/``width``/``height``/``extent`` as a small JSON object without transferring any
    pixel data; :attr:`probe_params` uses this mode so the liveness probe this source
    participates in costs a few hundred bytes rather than an actual image download.
    """

    name = "usgs_3dep_elevation_raster"
    description = (
        "Gridded elevation (GeoTIFF) over a bounding box from the USGS 3DEP bare-earth DEM "
        "ImageServer, for reducing onto polygons rather than reading at a single point."
    )
    expects = "raster"
    #: A small bbox in Houston, matching :data:`Elevation.probe_params`'s point, with
    #: ``metadata_only`` set so the probe costs a JSON response of a few hundred bytes rather
    #: than an actual pixel download.
    probe_params = {
        "bbox": (-95.38, 29.75, -95.36, 29.77),
        "bbox_epsg": 4326,
        "width": 4,
        "height": 4,
        "metadata_only": True,
    }

    #: What build_request (and expected_body_type/parse, which both re-read metadata_only)
    #: actually consult in **params. Declared for the same reason as
    #: beacon/sources/cms_hospitals.py::Hospitals.PARAMETERS: without this, describe_source
    #: falls back to introspecting fetch's signature, whose only named parameter is
    #: 'manifest', and an agent choosing how to size an export gets told nothing truthful
    #: about what this source actually accepts.
    PARAMETERS: ClassVar[dict[str, str]] = {
        "bbox": (
            "Bounding box as (xmin, ymin, xmax, ymax) in bbox_epsg. Required -- "
            "build_request raises ValueError without it; unlike a point query, a raster "
            "export has no sensible default extent."
        ),
        "bbox_epsg": "EPSG code the bbox coordinates are in. Defaults to 4326.",
        "width": (
            f"Output raster width in pixels, from 1 up to {_MAX_EXPORT_PIXELS} (the "
            "service's own maxImageWidth cap; a larger request is rejected by the service "
            "itself, not merely slow). Required for a real export; a metadata_only probe "
            "defaults it to 4."
        ),
        "height": (
            f"Output raster height in pixels, from 1 up to {_MAX_EXPORT_PIXELS} "
            "(maxImageHeight). Required for a real export; a metadata_only probe defaults "
            "it to 4."
        ),
        "metadata_only": (
            "If true, request only the export's extent/size/spatial reference as a small "
            "JSON object (f=json) instead of downloading pixel data (f=image). Defaults to "
            "false. Use this to check what an export would return before paying for the "
            "download."
        ),
        "nodata": (
            "Sentinel value written into the returned GeoTIFF's nodata tag for pixels "
            "outside data coverage. Defaults to -9999.0, chosen outside the service's "
            "documented elevation range of roughly -60 to 3922 meters; omitting it would "
            "leave the nodata tag unset even though out-of-coverage pixels can still appear "
            "in the response."
        ),
        "interpolation": (
            "Resampling method the service applies when reprojecting, e.g. "
            "'RSP_BilinearInterpolation' (the default) or 'RSP_NearestNeighbor'."
        ),
    }

    #: No county filter exists on an ImageServer export -- there is no where clause here at
    #: all, ArcGIS FeatureServer or otherwise. Narrow by bbox instead, as probe_params above
    #: does; see beacon.spatial.zonal for reducing the returned grid onto county polygons.
    COUNTY_FILTER_EXAMPLE: str | None = None

    def expected_body_type(self, **params: Any) -> BodyType:
        """A ``metadata_only`` request gets ``f=json`` and answers with plain JSON; a real
        export gets ``f=image`` and answers with raster bytes.

        Without this override, every call would be checked against the class-wide
        ``expects = "raster"`` and the metadata probe's JSON body would be rejected for not
        being an image, even though JSON is exactly what that request asked for.
        """
        return "json" if params.get("metadata_only") else self.expects

    def build_request(self, **params: Any) -> tuple[str, dict[str, Any]]:
        if "bbox" not in params:
            raise ValueError(
                "RasterElevation.build_request requires 'bbox' as an (xmin, ymin, xmax, ymax) "
                "tuple; unlike a point query, a raster export has no sensible default extent."
            )
        xmin, ymin, xmax, ymax = params["bbox"]
        bbox_epsg = params.get("bbox_epsg", 4326)
        metadata_only = bool(params.get("metadata_only", False))
        width = params.get("width")
        height = params.get("height")

        if metadata_only:
            # No pixels are downloaded in this mode, so a caller who only wants a liveness
            # check should not also have to invent a resolution.
            width = width if width is not None else 4
            height = height if height is not None else 4
        else:
            if not width or not height:
                raise ValueError(
                    "RasterElevation.build_request requires explicit 'width' and 'height' in "
                    "pixels for a real export. There is no default because an unbounded "
                    "request is the specific failure this guard exists to prevent; see the "
                    "class docstring."
                )
            for dim_name, dim_value in (("width", width), ("height", height)):
                if not (0 < dim_value <= _MAX_EXPORT_PIXELS):
                    raise ValueError(
                        f"RasterElevation.build_request: {dim_name}={dim_value} must be in "
                        f"(0, {_MAX_EXPORT_PIXELS}]. The service's own root response reports "
                        f"maxImageWidth/maxImageHeight of {_MAX_EXPORT_PIXELS} pixels; a "
                        "request past that cap is rejected by the service, not merely slow."
                    )

        query: dict[str, Any] = {
            "f": "json" if metadata_only else "image",
            "format": "tiff",
            "bbox": ",".join(str(v) for v in (xmin, ymin, xmax, ymax)),
            "bboxSR": bbox_epsg,
            "size": f"{width},{height}",
            "pixelType": "F32",
            "noData": params.get("nodata", _EXPORT_NODATA),
            "noDataInterpretation": "esriNoDataMatchAny",
            "interpolation": params.get("interpolation", "RSP_BilinearInterpolation"),
        }
        return f"{RASTER_IMAGE_SERVER_URL}/exportImage", query

    def parse(self, body: Any, **params: Any) -> Payload:
        url = f"{RASTER_IMAGE_SERVER_URL}/exportImage"

        if params.get("metadata_only"):
            if not isinstance(body, dict) or "extent" not in body:
                raise AcquisitionError(
                    f"{self.name} metadata probe returned an unexpected body: {body!r}"
                )
            spatial_ref = body.get("extent", {}).get("spatialReference", {})
            epsg = spatial_ref.get("latestWkid") or spatial_ref.get("wkid")
            return Payload(
                data=body,
                source=self.name,
                url=url,
                body_type="json",
                epsg=epsg,
                n_records=1,
            )

        with MemoryFile(body) as memfile, memfile.open() as dataset:
            epsg = dataset.crs.to_epsg() if dataset.crs is not None else None
            n_pixels = dataset.width * dataset.height

        if epsg is None:
            raise AcquisitionError(
                f"{self.name} returned a raster with no readable EPSG in its embedded CRS; "
                "refusing to assume EPSG:3857 silently just because that is what the service "
                "documents as its native reference."
            )

        return Payload(
            data=body,
            source=self.name,
            url=url,
            body_type="raster",
            epsg=epsg,
            n_records=n_pixels,
        )
