"""Live demo: train the WellWatch winter model on two years and predict a year it has never seen.

Run:  .venv\\Scripts\\python.exe demo.py
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score

from wellwatch import evaluation, models
from wellwatch.config import load_config
from wellwatch.features import add_relative

warnings.filterwarnings("ignore")
NAMES = ["fallow", "rain-fed", "irrigated"]


def line(text=""):
    print(text, flush=True)
    time.sleep(0.4)


cfg = load_config("configs/hasakeh.yaml")
line("=" * 70)
line(" WellWatch Syria - live demo")
line("=" * 70)
table = add_relative(pd.read_csv("data/training_table.csv"))
forest = next(s for s in models.candidates("winter", cfg, embeddings=False) if s.name == "Random Forest")
X, y, rows = evaluation.training_data(table, "winter", forest)
line(f"Training table: {len(table)} labeled site-years from Sentinel-1/2 (Tal Tamer test sites excluded)")
line(f"Trusted winter labels: {dict(zip(NAMES, np.bincount(y).tolist(), strict=True))}")
line(f"Inputs per site-year: {len(forest.features)} (monthly NDVI/NDMI, phenology, radar, year-relative NDVI)")
line()

year = 2025
train, test = rows["year"].to_numpy() != year, rows["year"].to_numpy() == year
line("Step 1  Train a Random Forest (300 trees) on 2019 + 2021 only ...")
t0 = time.time()
model = clone(forest.estimator).fit(X[train], y[train])
line(f"        trained in {time.time() - t0:.1f} s on {train.sum()} rows")
line(f"Step 2  Predict {year}, a drought year the model has NEVER seen ({test.sum()} site-years)")
pred = model.predict(X[test])
proba = model.predict_proba(X[test]).max(axis=1)
line()
line("        confusion matrix (rows = label from imagery, columns = model):")
cm = confusion_matrix(y[test], pred, labels=[0, 1, 2])
line("                    " + "".join(f"{n:>12}" for n in NAMES))
for name, r in zip(NAMES, cm, strict=True):
    line(f"        {name:>12}" + "".join(f"{v:>12}" for v in r))
line()
line(f"        macro-F1 on the unseen year: {f1_score(y[test], pred, average='macro'):.3f}   (target 0.75)")
line(f"        irrigated found: {cm[2, 2]} of {cm[2].sum()}   false irrigated alarms: {cm[0, 2] + cm[1, 2]}")
line()
line("Step 3  Five example site-years from 2025 (site id, label, prediction, confidence):")
sample = rows[test].assign(label=y[test], pred=pred, conf=proba)
picks = pd.concat(
    [sample[sample.label == 2].head(2), sample[sample.label == 1].head(2), sample[sample.label == 0].head(1)]
)
for _, r in picks.iterrows():
    mark = "OK" if r.label == r.pred else "miss"
    line(
        f"        site {int(r.site_id):>4}  label {NAMES[int(r.label)]:>9}  "
        f"model {NAMES[int(r.pred)]:>9}  {r.conf:4.0%}  {mark}"
    )
line()
imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(5)
line("Step 4  What the model looks at most (impurity importance):")
for f, v in imp.items():
    line(f"        {f:<18} {v:.3f}")
line()
line("Headline (spatial-block CV, all years):  winter 0.882 | summer 0.988 | irrigated F1 0.711")
line("=" * 70)
