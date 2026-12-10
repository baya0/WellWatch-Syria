"""Permutation importance (macro-F1) on held-out spatial folds, winter Random Forest."""

import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

from wellwatch import evaluation, models
from wellwatch.config import load_config
from wellwatch.features import add_relative

cfg = load_config("configs/hasakeh.yaml")
t = add_relative(pd.read_csv("data/training_table.csv"))
forest = next(s for s in models.candidates("winter", cfg, embeddings=False) if s.name == "Random Forest")
X, y, rows = evaluation.training_data(t, "winter", forest)
parts = []
for fit, held in GroupKFold(5).split(X, y, rows["block_id"]):
    m = clone(forest.estimator).fit(X.iloc[fit], y[fit])
    r = permutation_importance(m, X.iloc[held], y[held], scoring="f1_macro", n_repeats=5, random_state=0, n_jobs=-1)
    parts.append(pd.Series(r.importances_mean, index=X.columns))
imp = pd.concat(parts, axis=1).mean(axis=1).sort_values(ascending=False)
imp.round(4).to_csv("reports/experiments/permutation_importance_winter.csv", header=["macro_f1_drop"])
print(imp.head(15).round(4).to_string())
print("features with ~zero importance:", int((imp.abs() < 0.001).sum()), "of", len(imp))
