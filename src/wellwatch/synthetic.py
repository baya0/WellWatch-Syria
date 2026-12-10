"""Fake tables with the real schema, for tests and for dry runs before labels exist.

Nothing here is data. The curves follow the story WellWatch relies on (rainfed wheat
fails in drought years, irrigated wheat does not, summer crops need water) so code
can be written and checked on day one. Every frame is tagged ``attrs["synthetic"]``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .features import EMBEDDING
from .seasons import MONTHS, WINTER_MONTHS
from .sites import add_blocks

RAIN = {2019: 1.6, 2021: 0.67, 2025: 0.73, 2026: 1.3}
_T = np.arange(12)


def _bump(amplitude, centre, width):
    return amplitude * np.exp(-0.5 * ((_T - centre) / width) ** 2)


def training_table(
    cfg: Config, n_sites: int = 320, seed: int = 0, embeddings_until: int = 2024, years=None
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    west, south, east, north = cfg.region.study_bbox
    tw, ts, te, tn = cfg.region.test_bbox
    in_test = rng.random(n_sites) < 0.15
    sites = pd.DataFrame(
        {
            "site_id": np.arange(1, n_sites + 1),
            "lon": np.where(in_test, rng.uniform(tw, te, n_sites), rng.uniform(west, east, n_sites)),
            "lat": np.where(in_test, rng.uniform(ts, tn, n_sites), rng.uniform(south, north, n_sites)),
            "test_area": in_test.astype(int),
            "kind": rng.choice(["irrigated", "rainfed", "fallow"], n_sites, p=[0.25, 0.55, 0.20]),
            "summer_crop": rng.random(n_sites) < 0.5,
        }
    )
    sites = add_blocks(sites, cfg)
    centres = {c: rng.normal(0, 1, 64) for c in (0, 1, 2)}

    rows = []
    for site in sites.itertuples():
        for year in years or cfg.years.labeled:
            rain = RAIN.get(year, 1.0) + rng.normal(0, 0.05)
            winter = {"irrigated": 2, "rainfed": 1, "fallow": 0}[site.kind]
            if winter == 1 and rain < 1 and rng.random() < 0.25:
                winter = 0  # the crop failed outright
            vigour = rng.uniform(0.7, 1.15)  # soil, sowing date and water supply differ between fields
            shift = rng.normal(0, 0.3)
            winter_curve = {
                2: _bump(0.62 * vigour, 5.6 + shift, 1.5),
                1: _bump(0.6 * vigour * np.clip(rain - 0.25, 0.15, 1.0), 5.2 + shift, 1.3),
                0: _bump(0.06 * vigour, 5.0, 1.5),
            }[winter]
            ndvi = 0.12 + rng.normal(0, 0.03) + winter_curve
            summer = int(site.kind == "irrigated" and site.summer_crop and rng.random() < 0.85)
            if summer:
                ndvi = ndvi + _bump(0.5 * vigour, 9.5, 1.0)
            ndvi = np.clip(ndvi + rng.normal(0, 0.06, 12), -0.1, 0.95)
            ndmi = 0.8 * ndvi - 0.2 + rng.normal(0, 0.03, 12)
            if rng.random() < 0.05:  # labelers make mistakes, so the fake ones do too
                winter = int(rng.integers(0, 3))

            row = {
                "site_id": site.site_id,
                "year": year,
                "lon": site.lon,
                "lat": site.lat,
                "block_id": site.block_id,
                "test_area": site.test_area,
                "winter_class": winter,
                "summer_class": summer,
                "winter_conf": rng.choice(["high", "medium", "low"], p=[0.7, 0.25, 0.05]),
                "summer_conf": rng.choice(["high", "medium", "low"], p=[0.8, 0.17, 0.03]),
            }
            row.update({f"ndvi_{m}": v for m, v in zip(MONTHS, ndvi, strict=True)})
            row.update({f"ndmi_{m}": v for m, v in zip(MONTHS, ndmi, strict=True)})
            row.update(_phenology(ndvi, cfg.imagery.green_ndvi))
            for period, (a, b) in {"win": (2, 5), "spr": (5, 8), "sum": (8, 11)}.items():
                vh = -24 + 16 * ndvi[a:b].mean() + rng.normal(0, 1.0)
                vv = vh + 6.5 + rng.normal(0, 0.8)
                row.update({f"vv_{period}": vv, f"vh_{period}": vh, f"cr_{period}": vh - vv})
            row["rain_anom"] = rain
            row["n_clear_winter"] = int(rng.integers(6, 30))
            embedding = centres[winter] * 0.6 + rng.normal(0, 1, 64)
            embedding = embedding / np.linalg.norm(embedding)
            row.update(
                {
                    name: (v if year <= embeddings_until else np.nan)
                    for name, v in zip(EMBEDDING, embedding, strict=True)
                }
            )
            rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs["synthetic"] = True
    return table


def _phenology(ndvi: np.ndarray, green: float) -> dict[str, float]:
    month = dict(zip(MONTHS, ndvi, strict=True))
    winter = np.array([month[m] for m in WINTER_MONTHS])
    return {
        "ndvi_peak": winter.max(),
        "ndvi_peak_month": float(winter.argmax()),
        "green_months": float((ndvi > green).sum()),
        "ndvi_summer": (month["jul"] + month["aug"]) / 2,
        "ndvi_drop": month["apr"] - month["jun"],
        "ndvi_late": (month["may"] + month["jun"]) / 2,
    }


def cell_stats(cfg: Config, years=None, n_cells: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    years = list(years or cfg.years.mapped)
    west, south, east, north = cfg.region.study_bbox
    pressure = rng.beta(0.6, 3.0, n_cells)
    failing = rng.random(n_cells) < 0.03  # wells that dry up in the last mapped year
    df = pd.DataFrame(
        {
            "cell_id": np.arange(n_cells) + 50_000_000,
            "lon": rng.uniform(west, east, n_cells),
            "lat": rng.uniform(south, north, n_cells),
            "crop_frac": rng.beta(2, 2, n_cells),
            "district": rng.choice(["Al-Hasakeh", "Quamishli", "Al-Malikeyyeh", "Ras Al Ain"], n_cells),
            "truth_failing": failing,
        }
    )
    for i, y in enumerate(years):
        rain = RAIN.get(y, 1.0)
        # Farmers pump more in a drought winter and less in a wet one; summer always needs pumping.
        need = 1.3 if rain < 0.75 else (0.55 if rain >= 1.2 else 0.9)
        winter = pressure * need * rng.lognormal(0, 0.15, n_cells)
        summer = 0.6 * pressure * rng.lognormal(0, 0.2, n_cells)
        if i == len(years) - 1:
            winter, summer = np.where(failing, winter * 0.2, winter), np.where(failing, summer * 0.2, summer)
        df[f"gw_w{y}"] = np.clip(winter, 0, 1)
        df[f"gw_s{y}"] = np.clip(summer, 0, 1)
        df[f"unk_w{y}"] = np.clip(rng.beta(1, 12, n_cells), 0, 1)
        df[f"sw_w{y}"] = np.clip(rng.beta(1, 30, n_cells), 0, 1)
        df[f"irr_w{y}"] = np.clip(df[f"gw_w{y}"] + df[f"unk_w{y}"] + df[f"sw_w{y}"], 0, 1)
        df[f"conf_w{y}"] = rng.uniform(55, 95, n_cells)
    df.attrs["synthetic"] = True
    return df


def rainfall_totals(cfg: Config, seed: int = 0) -> pd.DataFrame:
    """Season totals in the schema of `wellwatch rainfall`, from the baseline to the last mapped year."""
    rng = np.random.default_rng(seed)
    years = np.arange(cfg.rainfall.baseline[0], max(cfg.years.mapped) + 1)
    normal = 330.0
    chirps = np.array([normal * RAIN.get(int(y), rng.gamma(16, 1 / 16)) for y in years])
    era5 = chirps * rng.lognormal(0.1, 0.12, len(years))  # ERA5-Land reads wetter here, with scatter
    v2 = np.where(years <= 2025, chirps * rng.lognormal(0, 0.05, len(years)), np.nan)
    df = pd.DataFrame({"season_end": years, "chirps_mm": chirps, "era5_mm": era5, "chirps_v2_mm": v2}).round(1)
    df.attrs["synthetic"] = True
    return df


def class_areas(cfg: Config, years=None, seed: int = 0) -> pd.DataFrame:
    """Mapped class areas per year in the schema of `wellwatch areas`."""
    rng = np.random.default_rng(seed)
    years = list(years or cfg.years.mapped)
    farmland = 9000.0
    rows = []
    for y in years:
        rain = RAIN.get(y, 1.0)
        need = 1.15 if rain < 0.75 else (0.85 if rain >= 1.2 else 1.0)
        irrigated = 1500 * need * rng.lognormal(0, 0.05)
        rainfed = min(4200 * min(rain, 1.4) * rng.lognormal(0, 0.06), farmland - irrigated - 500)
        conf = 70 if y <= 2018 else 82  # top-of-atmosphere months and sparse radar
        rows.append(
            {
                "year": y,
                "fallow_km2": farmland - irrigated - rainfed,
                "rainfed_km2": rainfed,
                "irrigated_km2": irrigated,
                "summer_irrigated_km2": 600 * rng.lognormal(0, 0.06),
                "conf_km2": conf * farmland,
            }
        )
    df = pd.DataFrame(rows).round(1)
    df.attrs["synthetic"] = True
    return df


def spot_sample(cfg: Config, year: int = 2026, per_class: int = 50, seed: int = 0) -> pd.DataFrame:
    """A spot-check export in the schema of `wellwatch spotcheck`."""
    rng = np.random.default_rng(seed)
    areas = class_areas(cfg, [year], seed).iloc[0]
    west, south, east, north = cfg.region.study_bbox
    rows = []
    for code, name in ((0, "fallow"), (1, "rainfed"), (2, "irrigated")):
        for _ in range(per_class):
            rows.append(
                {
                    "lon": rng.uniform(west, east),
                    "lat": rng.uniform(south, north),
                    "year": year,
                    "map_class": code,
                    "stratum_km2": areas[f"{name}_km2"],
                }
            )
    df = pd.DataFrame(rows)
    df.attrs["synthetic"] = True
    return df


def fill_spot_sheet(sheet: pd.DataFrame, key: pd.DataFrame, accuracy: float = 0.85, seed: int = 0) -> pd.DataFrame:
    """Pretend labelers filled the blind sheet: right with probability ``accuracy``."""
    rng = np.random.default_rng(seed)
    truth = key.set_index("site_id")["map_class"]
    filled = sheet.copy()
    right = rng.random(len(filled)) < accuracy
    other = (truth.loc[filled.site_id].to_numpy() + rng.integers(1, 3, len(filled))) % 3
    filled["winter_class"] = np.where(right, truth.loc[filled.site_id].to_numpy(), other)
    filled["winter_conf"] = rng.choice(["high", "medium", "low"], len(filled), p=[0.6, 0.3, 0.1])
    filled.attrs["synthetic"] = True
    return filled


def site_features(cfg: Config, n_sites: int = 320, seed: int = 0) -> pd.DataFrame:
    """Model inputs at every site in every mapped year, in the schema of `wellwatch site-features`."""
    from .features import SENTINEL

    table = training_table(cfg, n_sites=n_sites, seed=seed, years=cfg.years.mapped)
    df = table[["site_id", "year", "lon", "lat", *SENTINEL]].copy()
    df.attrs["synthetic"] = True
    return df
