"""Season rainfall and drought years.

Earth Engine only extracts the raw October-May totals; deciding which seasons were
droughts is plain pandas, so it can be tested and changed without touching imagery.
"""

from __future__ import annotations

import ee
import pandas as pd
from scipy import stats

from . import catalog
from .seasons import rain_season

CHIRPS_SCALE_M = 5566
ERA5_SCALE_M = 11132


COLUMNS = ("season_end", "chirps_mm", "era5_mm", "chirps_v2_mm")


def season_totals(region: ee.Geometry, first_year: int, last_year: int) -> ee.FeatureCollection:
    """One feature per season (named by the year it ends) with CHIRPS and ERA5-Land totals in mm.

    ``chirps_mm`` is CHIRPS v3, the record every decision uses. ``chirps_v2_mm`` is the
    older v2.0, only for the seasons it covers completely; later seasons leave it empty.
    """
    chirps = ee.ImageCollection(catalog.CHIRPS).select("precipitation")
    chirps_v2 = ee.ImageCollection(catalog.CHIRPS_V2_DAILY).select("precipitation")
    era5 = ee.ImageCollection(catalog.ERA5_LAND_MONTHLY).select("total_precipitation_sum")

    def regional_mean(image: ee.Image, band: str, scale: int) -> ee.ComputedObject:
        return image.reduceRegion(ee.Reducer.mean(), region, scale, maxPixels=1e10).get(band)

    rows = []
    for year in range(first_year, last_year + 1):
        start, end = (d.isoformat() for d in rain_season(year))
        values = {
            "season_end": year,
            "chirps_mm": regional_mean(chirps.filterDate(start, end).sum(), "precipitation", CHIRPS_SCALE_M),
            "era5_mm": regional_mean(
                era5.filterDate(start, end).sum().multiply(1000),  # metres to mm
                "total_precipitation_sum",
                ERA5_SCALE_M,
            ),
        }
        if year <= catalog.CHIRPS_V2_LAST_SEASON:
            values["chirps_v2_mm"] = regional_mean(
                chirps_v2.filterDate(start, end).sum(), "precipitation", CHIRPS_SCALE_M
            )
        rows.append(ee.Feature(None, values))
    return ee.FeatureCollection(rows)


SPI_DRY = -1.0  # McKee et al. (1993): -1 or lower is "moderately dry" or worse


def with_anomalies(totals: pd.DataFrame, baseline: tuple[int, int], drought_below_pct: float) -> pd.DataFrame:
    """Add each season's rain as a percent of the baseline mean, a drought flag, and the SPI.

    The drought flag (below ``drought_below_pct`` of normal) is the project's definition.
    The Standardized Precipitation Index is a second opinion that climate reviewers expect.
    """
    df = totals.sort_values("season_end").reset_index(drop=True).copy()
    in_baseline = df["season_end"].between(*baseline)
    if in_baseline.sum() < 0.8 * (baseline[1] - baseline[0] + 1):
        raise ValueError(f"the table does not cover the baseline seasons {baseline[0]}-{baseline[1]}")
    normal = df.loc[in_baseline, "chirps_mm"].mean()
    df["pct_of_normal"] = 100 * df["chirps_mm"] / normal
    df["drought"] = df["pct_of_normal"] < drought_below_pct
    df["spi"] = spi(df["chirps_mm"], df.loc[in_baseline, "chirps_mm"])
    df["dry_by_spi"] = df["spi"] <= SPI_DRY
    return df


def spi(totals: pd.Series, baseline: pd.Series) -> pd.Series:
    """Standardized Precipitation Index of season totals against a baseline.

    A gamma distribution is fitted to the baseline seasons; each total is turned into
    its cumulative probability and then into a standard normal score. October-May
    totals here are never zero, so the zero-rain correction of the full SPI is not needed.
    """
    values = baseline.dropna().to_numpy(dtype=float)
    if len(values) < 10 or values.std() == 0:
        return pd.Series(float("nan"), index=totals.index)
    shape, loc, scale = stats.gamma.fit(values, floc=0)
    return pd.Series(
        stats.norm.ppf(stats.gamma.cdf(totals.to_numpy(dtype=float), shape, loc=loc, scale=scale)), index=totals.index
    )


def agreement(table: pd.DataFrame, other: str = "era5_mm") -> dict:
    """How closely CHIRPS agrees with another record on season totals (Pearson r)."""
    if other not in table:
        return {"r": float("nan"), "seasons": 0}
    both = table.dropna(subset=["chirps_mm", other])
    return {"r": round(float(both["chirps_mm"].corr(both[other])), 3), "seasons": len(both)}


def drought_report(totals: pd.DataFrame, cfg) -> pd.DataFrame:
    """Every season since the first mapped year, judged three ways.

    ``drought`` is the project's rule (below ``drought_below_pct`` of normal in CHIRPS v3).
    ``dry_by_spi`` is the standard index. ``drought_v2`` repeats the rule on CHIRPS v2.0,
    against v2's own normal, for the seasons v2 covers. ``agree`` is False when they
    disagree: say so whenever that season is presented.
    """
    r = cfg.rainfall
    table = with_anomalies(totals, r.baseline, r.drought_below_pct)
    table["pct_of_normal_v2"], table["drought_v2"] = float("nan"), None
    if "chirps_v2_mm" in table and table["chirps_v2_mm"].notna().any():
        v2 = with_anomalies(
            table[["season_end", "chirps_v2_mm"]].dropna().rename(columns={"chirps_v2_mm": "chirps_mm"}),
            r.baseline,
            r.drought_below_pct,
        ).set_index("season_end")
        table["pct_of_normal_v2"] = table["season_end"].map(v2["pct_of_normal"])
        table["drought_v2"] = table["season_end"].map(v2["drought"])
    report = table[table["season_end"] >= min(cfg.years.mapped)].copy()
    same_in_v2 = report["drought_v2"].isna() | (report["drought_v2"] == report["drought"])
    report["agree"] = (report["drought"] == report["dry_by_spi"]) & same_in_v2
    report["labeled"] = report["season_end"].isin(cfg.years.labeled)
    columns = ["season_end", "chirps_mm", "era5_mm", "pct_of_normal", "spi", "drought", "dry_by_spi"]
    columns += ["pct_of_normal_v2", "drought_v2", "agree", "labeled"]
    rounding = {"chirps_mm": 1, "era5_mm": 1, "pct_of_normal": 1, "spi": 2, "pct_of_normal_v2": 1}
    return report[[c for c in columns if c in report]].round(rounding).reset_index(drop=True)


def drought_years(table: pd.DataFrame, years) -> list[int]:
    years = set(years)
    picked = table.loc[table["drought"] & table["season_end"].isin(years), "season_end"]
    return sorted(int(y) for y in picked)
