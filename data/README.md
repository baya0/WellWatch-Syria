# data/

Working files, kept out of Git (see `.gitignore`): they live in the `WellWatch` folder of Google
Drive, where the Earth Engine exports land. Download them here to run the offline steps on a laptop.

| File | Made by | Used by |
|---|---|---|
| `rainfall_totals.csv` | `wellwatch rainfall` | `wellwatch drought`, `rank`, `areas-check`, notebook 01 |
| `sites_candidates.csv` | `wellwatch sites` | `wellwatch sheet` |
| `labels/label_sheet.csv`, `labels/label_sheet_second.csv` | `wellwatch sheet` | Google Sheets, for labeling |
| `labels/labels.csv`, `labels/labels_second.csv` | the team, downloaded from Google Sheets | `wellwatch labels`, `wellwatch table` |
| `training_table.csv` | `wellwatch table` | `wellwatch evaluate`, notebooks 04 and 05 |
| `cell_stats.csv` | `wellwatch cells` | `wellwatch rank` |
| `site_features.csv` | `wellwatch site-features` | `wellwatch years-check` |
| `class_areas.csv` | `wellwatch areas` | `wellwatch areas-check` |
| `spotcheck_2026_sample.csv` | `wellwatch spotcheck --year 2026` | `wellwatch spotcheck-sheet` |
| `spotcheck/spotcheck_2026_sheet.csv` | `wellwatch spotcheck-sheet` | the labelers (blind), `push-sites --name`, `spotcheck-score` |
| `spotcheck/spotcheck_2026_key.csv` | `wellwatch spotcheck-sheet` | `wellwatch spotcheck-score` only: it holds the map's answers, so keep it from the labelers until they finish |

Label coordinates point at real fields. If the labels are ever published, round `lon` and `lat`
to two decimals first.
