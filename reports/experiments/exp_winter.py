"""Winter model experiments on training rows only (Tal Tamer untouched).
Scores: spatial-block CV (10 km and 20 km blocks), each held-out year, irrigated-vs-rest F1."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from wellwatch.config import load_config
from wellwatch.evaluation import usable
from wellwatch.features import PHENOLOGY, RADAR, SENTINEL, SPECTRAL
from wellwatch.models import random_forest
from wellwatch.sites import block_id

cfg = load_config("configs/hasakeh.yaml")
t = pd.read_csv("data/training_table.csv")
ref_lat = float(t.lat.mean())
t["block20"] = [block_id(x, y, 20, ref_lat) for x, y in zip(t.lon, t.lat)]

# Year-relative greenness: value minus that year's median over all training sites (label-free).
NDVI_COLS = [c for c in SPECTRAL if c.startswith("ndvi")] + ["ndvi_peak", "ndvi_late", "ndvi_summer", "ndvi_drop"]
train_sites = t[t.test_area == 0]
med = train_sites.groupby("year")[NDVI_COLS].median()
for c in NDVI_COLS:
    t["rel_" + c] = t[c] - t.year.map(med[c])
REL = tuple("rel_" + c for c in NDVI_COLS)

u = usable(t, "winter")
y = u.winter_class.to_numpy()
yr = u.year.to_numpy()


def score(name, feats, est=None):
    est = est if est is not None else random_forest(cfg)
    X = u[list(feats)]
    out = {"variant": name, "features": len(feats)}
    for col, key in (("block_id", "cv10"), ("block20", "cv20")):
        p = cross_val_predict(clone(est), X, y, groups=u[col], cv=GroupKFold(5))
        out[key] = f1_score(y, p, average="macro")
        if key == "cv10":
            out["irr_f1"] = f1_score(y == 2, p == 2)
    for hold in (2019, 2021, 2025):
        m = clone(est).fit(X[yr != hold], y[yr != hold])
        out[f"ho{hold}"] = f1_score(
            y[yr == hold], m.predict(X[yr == hold]), labels=[0, 1, 2], average="macro", zero_division=0
        )
    out["worst_ho"] = min(out["ho2019"], out["ho2021"], out["ho2025"])
    return out


NO_RAIN = tuple(f for f in SENTINEL if f != "rain_anom")
variants = [
    ("A all 40 (current)", SENTINEL),
    ("B without rain_anom", NO_RAIN),
    ("C all + year-relative NDVI", SENTINEL + REL),
    (
        "D year-relative NDVI + radar + ndmi, no raw NDVI, no rain",
        REL + RADAR + tuple(c for c in SPECTRAL if c.startswith("ndmi")),
    ),
    ("E without ndvi_peak_month", tuple(f for f in SENTINEL if f != "ndvi_peak_month")),
]
rows = [score(n, f) for n, f in variants]
res = pd.DataFrame(rows).round(3)
pd.set_option("display.width", 200)
print(res.to_string(index=False))
res.to_csv("reports/experiments/winter_feature_variants.csv", index=False)
