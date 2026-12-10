"""Region configuration.

A run is fully described by one YAML file under ``configs/``. Loading it into frozen
dataclasses gives autocompletion, catches typos early (unknown or missing keys fail
loudly) and makes it impossible to change a threshold halfway through a run.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass
from pathlib import Path

import yaml

BBox = tuple[float, float, float, float]


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Region:
    name: str
    slug: str
    country: str
    study_bbox: BBox
    pilot_bbox: BBox
    test_bbox: BBox
    utm_epsg: int


@dataclass(frozen=True)
class EarthEngine:
    project: str
    asset_root: str
    drive_folder: str


@dataclass(frozen=True)
class Years:
    mapped: tuple[int, ...]
    labeled: tuple[int, ...]


@dataclass(frozen=True)
class Rainfall:
    baseline: tuple[int, int]
    drought_below_pct: float


@dataclass(frozen=True)
class Imagery:
    cloud_score_min: float
    max_cloudy_pct: float
    green_ndvi: float
    s1_orbit_pass: str
    missing_value: float


@dataclass(frozen=True)
class WaterGroups:
    osm_asset: str
    near_m: float
    far_m: float
    canal_buffer_m: float
    min_water_frequency: float


@dataclass(frozen=True)
class Sampling:
    crop_points_per_stratum: int
    open_points_per_stratum: int
    test_points: int
    block_km: float
    seed: int
    labelers: tuple[str, ...]
    labeler_shares: tuple[float, ...]  # relative amount of sites per labeler, same order
    double_label_every: int


@dataclass(frozen=True)
class Model:
    n_trees: int
    min_leaf: int
    variables_per_split: int
    bag_fraction: float
    seed: int


@dataclass(frozen=True)
class Hotspots:
    cell_m: int
    min_crop_fraction: float
    irrigated_cell_share: float
    weights: dict[str, float]
    high_quantile: float
    medium_quantile: float
    failure_min_share: float
    failure_drop_ratio: float


@dataclass(frozen=True)
class Publish:
    repository: str
    site: str


@dataclass(frozen=True)
class Config:
    region: Region
    earth_engine: EarthEngine
    years: Years
    rainfall: Rainfall
    imagery: Imagery
    water_groups: WaterGroups
    sampling: Sampling
    model: Model
    hotspots: Hotspots
    publish: Publish

    def asset(self, name: str) -> str:
        """Full Earth Engine asset id for a WellWatch asset name."""
        return f"{self.earth_engine.asset_root}/{name}"


def load_config(path: str | Path) -> Config:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    config = _build(Config, raw, "config")
    _check(config)
    return config


def _build(cls: type, data: object, where: str):
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown, missing = set(data) - names, names - set(data)
    if unknown or missing:
        parts = []
        if unknown:
            parts.append(f"unknown keys {sorted(unknown)}")
        if missing:
            parts.append(f"missing keys {sorted(missing)}")
        raise ConfigError(f"{where}: " + "; ".join(parts))
    return cls(**{name: _coerce(hints[name], data[name], f"{where}.{name}") for name in names})


def _coerce(kind, value, where: str):
    if dataclasses.is_dataclass(kind):
        return _build(kind, value, where)
    origin = typing.get_origin(kind)
    if origin is tuple:
        item = typing.get_args(kind)[0]
        return tuple(item(v) for v in value)
    if origin is dict:
        return {str(k): float(v) for k, v in value.items()}
    try:
        return kind(value)
    except (TypeError, ValueError) as err:
        raise ConfigError(f"{where}: cannot read {value!r} as {kind.__name__}") from err


def _check(cfg: Config) -> None:
    for name in ("study_bbox", "pilot_bbox", "test_bbox"):
        west, south, east, north = getattr(cfg.region, name)
        if not (west < east and south < north):
            raise ConfigError(f"region.{name} must be [west, south, east, north]")
    if not set(cfg.years.labeled) <= set(cfg.years.mapped):
        raise ConfigError("years.labeled must be a subset of years.mapped")
    total = sum(cfg.hotspots.weights.values())
    if abs(total - 1) > 1e-6:
        raise ConfigError(f"hotspots.weights must add up to 1, they add up to {total:g}")
    if not cfg.water_groups.near_m < cfg.water_groups.far_m:
        raise ConfigError("water_groups.near_m must be smaller than far_m")
    s = cfg.sampling
    if len(s.labelers) < 2 or len(set(s.labelers)) != len(s.labelers):
        raise ConfigError("sampling.labelers needs at least two different names")
    if len(s.labeler_shares) != len(s.labelers) or min(s.labeler_shares) <= 0:
        raise ConfigError("sampling.labeler_shares needs one positive number per labeler")
