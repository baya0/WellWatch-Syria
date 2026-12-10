"""Earth Engine session, study areas and export tasks.

Exports are the only side effects in the pipeline. They are named after what they
contain (``map_2025``, ``wgroup_summer_2021``) and are skipped when the asset already
exists, so any step can be re-run safely after a failure.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass

import ee

from . import catalog
from .config import Config, ConfigError

log = logging.getLogger(__name__)
PLACEHOLDER = "YOUR-PROJECT-ID"

_UNSAFE = re.compile(r"[^A-Za-z0-9_.,:;-]")
_DONE = {"COMPLETED", "FAILED", "CANCELLED"}


def connect(cfg: Config) -> None:
    """Initialise Earth Engine for the configured Cloud project, signing in if needed."""
    if PLACEHOLDER in (cfg.earth_engine.project, cfg.earth_engine.asset_root.split("/")[1]):
        raise ConfigError("set earth_engine.project and asset_root in the config to your Earth Engine Cloud project")
    try:
        ee.Initialize(project=cfg.earth_engine.project)
    except Exception:  # no stored credentials yet, or they expired
        ee.Authenticate()
        ee.Initialize(project=cfg.earth_engine.project)


@dataclass(frozen=True)
class Areas:
    study: ee.Geometry
    pilot: ee.Geometry
    test: ee.Geometry

    @property
    def train(self) -> ee.Geometry:
        """The study area without the test area, so test sites never leak into training."""
        return self.study.difference(self.test, 100)

    def get(self, name: str) -> ee.Geometry:
        if name not in ("study", "pilot", "test", "train"):
            raise ValueError(f"unknown area {name!r}")
        return getattr(self, name)


def areas(cfg: Config) -> Areas:
    country = (
        ee.FeatureCollection(catalog.GAUL_COUNTRIES).filter(ee.Filter.eq("ADM0_NAME", cfg.region.country)).geometry()
    )

    def clipped(bbox) -> ee.Geometry:
        return ee.Geometry.Rectangle(list(bbox)).intersection(country, 100)

    r = cfg.region
    return Areas(study=clipped(r.study_bbox), pilot=clipped(r.pilot_bbox), test=clipped(r.test_bbox))


def asset_exists(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
    except ee.EEException:
        return False
    return True


def ensure_folder(cfg: Config) -> None:
    root = cfg.earth_engine.asset_root
    if not asset_exists(root):
        ee.data.createAsset({"type": "FOLDER"}, root)
        log.info("created asset folder %s", root)


def task_name(name: str) -> str:
    """Earth Engine task descriptions allow a limited alphabet and 100 characters."""
    return _UNSAFE.sub("_", name)[:100]


def table_to_drive(fc: ee.FeatureCollection, name: str, cfg: Config, selectors=None) -> ee.batch.Task:
    return ee.batch.Export.table.toDrive(
        collection=fc,
        description=task_name(name),
        folder=cfg.earth_engine.drive_folder,
        fileNamePrefix=name,
        fileFormat="CSV",
        selectors=list(selectors) if selectors else None,
    )


# Asset exports are created with overwrite=True; whether an existing asset is really
# replaced is decided in start(), which skips it unless asked to overwrite.


def table_to_asset(fc: ee.FeatureCollection, name: str, cfg: Config) -> ee.batch.Task:
    return ee.batch.Export.table.toAsset(
        collection=fc, description=task_name(name), assetId=cfg.asset(name), overwrite=True
    )


def image_to_asset(
    image: ee.Image,
    name: str,
    region: ee.Geometry,
    cfg: Config,
    *,
    scale: float,
    pyramiding: dict[str, str],
) -> ee.batch.Task:
    return ee.batch.Export.image.toAsset(
        image=image,
        description=task_name(name),
        assetId=cfg.asset(name),
        region=region,
        scale=scale,
        crs=f"EPSG:{cfg.region.utm_epsg}",
        maxPixels=1e13,
        pyramidingPolicy=pyramiding,
        overwrite=True,
    )


def start(task: ee.batch.Task, *, overwrite: bool = False) -> ee.batch.Task | None:
    """Start an export unless its target asset already exists."""
    asset_id = task.config.get("assetExportOptions", {}).get("earthEngineDestination", {}).get("name")
    if asset_id and not overwrite and asset_exists(asset_id):
        log.info("skipped %s: asset already exists", task.config.get("description"))
        return None
    task.start()
    log.info("started %s (%s)", task.config.get("description"), task.id)
    return task


def start_all(tasks: Iterable[ee.batch.Task], *, overwrite: bool = False) -> list[ee.batch.Task]:
    started = [start(t, overwrite=overwrite) for t in tasks]
    return [t for t in started if t is not None]


def wait(tasks: Iterable[ee.batch.Task], poll_s: int = 30) -> None:
    """Block until every task has finished; raise if any of them failed."""
    pending = {t.id: t for t in tasks if t is not None}
    failed: list[str] = []
    while pending:
        for task_id, task in list(pending.items()):
            status = task.status()
            if status["state"] in _DONE:
                name = status.get("description", task_id)
                if status["state"] != "COMPLETED":
                    failed.append(f"{name}: {status.get('error_message', status['state'])}")
                log.info("%s %s", name, status["state"].lower())
                del pending[task_id]
        if pending:
            time.sleep(poll_s)
    if failed:
        raise RuntimeError("export failed:\n  " + "\n  ".join(failed))
