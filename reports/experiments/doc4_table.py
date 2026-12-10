"""Model comparison for document 4: spatial-block CV macro-F1 and irrigated F1, both seasons, same rows."""

import warnings

warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from wellwatch import evaluation, models
from wellwatch.config import load_config
from wellwatch.features import MODEL_INPUTS, add_relative
from wellwatch.labels import IRRIGATED

cfg = load_config("configs/hasakeh.yaml")
t = add_relative(pd.read_csv("data/training_table.csv"))
tuned = RandomForestClassifier(
    n_estimators=500, min_samples_leaf=1, max_features=4, class_weight="balanced", n_jobs=-1, random_state=42
)
out = []
for season in ("winter", "summer"):
    specs = models.candidates(season, cfg)
    specs.insert(2, models.ModelSpec("Random Forest, tuned", tuned, MODEL_INPUTS))
    for s in specs:
        r = evaluation.spatial_cv(s, t, season)
        out.append(
            {
                "season": season,
                "model": s.name,
                "macro_f1": round(r.macro_f1, 3),
                "irrigated_f1": round(r.binary_f1(IRRIGATED[season]), 3),
                "rows": len(r.y_true),
            }
        )
res = pd.DataFrame(out)
print(res.to_string(index=False))
res.to_csv("reports/experiments/doc4_model_table.csv", index=False)
