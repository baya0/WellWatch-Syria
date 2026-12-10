"""Clean Sentinel-1 and Sentinel-2 collections.

Every function returns a lazy Earth Engine collection; nothing is computed until a
map is drawn or an export runs.
"""

from __future__ import annotations

from datetime import date

import ee

from . import catalog

S2_BANDS = ["B2", "B3", "B4", "B8", "B11"]


def sentinel2(
    region: ee.Geometry,
    start: date,
    end: date,
    *,
    cloud_score_min: float,
    max_cloudy_pct: float,
) -> ee.ImageCollection:
    """Cloud-masked Sentinel-2 scenes with ``ndvi``, ``ndmi`` and ``mndwi`` bands.

    Surface reflectance is used wherever it exists. In this region it starts late in
    2018, so for earlier months the Level-1C product takes its place; normalised
    differences change little between the two.
    """
    sr = _scenes(catalog.S2_SR, region, start, end, max_cloudy_pct)
    toa = _scenes(catalog.S2_TOA, region, start, end, max_cloudy_pct)
    scenes = ee.ImageCollection(ee.Algorithms.If(sr.size().gt(0), sr, toa))
    return _with_cloud_score(scenes, region, start, end).map(
        lambda img: _indices(img.updateMask(img.select("cs_cdf").gte(cloud_score_min)))
    )


def sentinel1(region: ee.Geometry, start: date, end: date, *, orbit_pass: str) -> ee.ImageCollection:
    """Sentinel-1 VV and VH backscatter in dB, one orbit direction only.

    Ascending and descending passes see the ground from opposite sides and differ by
    a few dB, so mixing them would add noise that looks like change.
    """
    return (
        ee.ImageCollection(catalog.S1_GRD)
        .filterBounds(region)
        .filterDate(start.isoformat(), end.isoformat())
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
        .select(["VV", "VH"])
    )


def no_data(bands: list[str]) -> ee.Image:
    """A fully masked image. Merged into a collection, it keeps the bands alive when no scene is clear."""
    return ee.Image.constant([0] * len(bands)).rename(bands).toFloat().updateMask(0)


def _scenes(collection_id: str, region, start: date, end: date, max_cloudy_pct: float):
    return (
        ee.ImageCollection(collection_id)
        .filterBounds(region)
        .filterDate(start.isoformat(), end.isoformat())
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloudy_pct))
        .select(S2_BANDS)
    )


def _with_cloud_score(scenes, region, start: date, end: date) -> ee.ImageCollection:
    # Cloud Score+ images share system:index with the Sentinel-2 scenes they score.
    scores = (
        ee.ImageCollection(catalog.CLOUD_SCORE_PLUS).filterBounds(region).filterDate(start.isoformat(), end.isoformat())
    )
    joined = ee.Join.saveFirst("cloud_score").apply(
        scenes, scores, ee.Filter.equals(leftField="system:index", rightField="system:index")
    )
    return ee.ImageCollection(joined).map(
        lambda img: ee.Image(img).addBands(ee.Image(ee.Image(img).get("cloud_score")).select("cs_cdf"))
    )


def _indices(img: ee.Image) -> ee.Image:
    return img.addBands(
        ee.Image.cat(
            [
                img.normalizedDifference(["B8", "B4"]).rename("ndvi"),
                img.normalizedDifference(["B8", "B11"]).rename("ndmi"),
                img.normalizedDifference(["B3", "B11"]).rename("mndwi"),
            ]
        )
    )
