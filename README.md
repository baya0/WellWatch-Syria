# WellWatch Syria

**Finding where groundwater is most likely under pressure, from space.**

**Live app:** [zinc-hour-472919-b2.projects.earthengine.app/view/wellwatch](https://zinc-hour-472919-b2.projects.earthengine.app/view/wellwatch)
(first version: 2019, 2025 and 2026; all years 2017-2026 follow in December 2026)

Wells cannot be seen from orbit. The water they lift can. WellWatch maps irrigated fields in
every season since 2017 and ranks 1 km areas where irrigation that probably comes from wells
stays high when the rain fails. The first region is northern Al-Hasakeh, from Ras al-Ain to
al-Malikiyah.

![Same area in a wet April, a drought April and a summer](docs/figures/drought_lens.png)

*Sentinel-2 greenness over the pilot area near Qamishli and al-Malikiyah, from our first Earth Engine test.*

## The idea

Almost all rain in north-east Syria falls between October and May. That gives three moments
that tell watered fields apart:

| Moment | What the satellite sees | What it tells us |
|---|---|---|
| Wet spring (April 2019) | almost every field is green | nothing yet: rain explains it |
| Drought spring (April 2021, April 2025) | only some fields stay green | rainfed wheat failed; the rest was watered |
| Summer (July and August) | a few green fields | no rain at all, so every one of them is irrigated |

Where that water comes from matters. REACH interviewed farmers in Tal Tamer in 2024 and 2025:
about 93% irrigate from private boreholes, three in four boreholes run on solar pumps, and 82%
say the groundwater has dropped over the past 20 years. Even along the Khabur, only about 2%
take water straight from the river. So WellWatch does not mask out land near rivers; it sorts
every irrigated field into **likely surface water**, **likely groundwater** or **source to be
checked**, and counts only the groundwater group as pressure.

A 1 km cell ranks high when groundwater-fed irrigation **stays high in drought years**, **runs
through the summer**, **persists season after season**, or **grows when the rain fails**. A
sharp drop after years of irrigation is flagged separately as a possible failed well.

**What it is not.** WellWatch does not measure groundwater levels or count wells. It points to
places to check first: for water authorities, agricultural and WASH partners, and projects that
install or rehabilitate wells and solar pumps. Results are published on a 1 km grid, never as
individual farms.

## How it works

```mermaid
flowchart TB
  subgraph EE[Google Earth Engine]
    S2[Sentinel-2 + Cloud Score+] --> F[Feature image: 40 features per pixel and year]
    S1[Sentinel-1 radar] --> F
    CH[CHIRPS rain] --> F
    AE[AlphaEarth embeddings] -.-> F
    F --> T[(Training table)]
    RF[Random Forest] --> M[Season maps 2017-2026]
    W[Water-source groups] --> C[1 km cell statistics]
    M --> C
  end
  L[Labels: ~400 sites x 3 years] --> T
  T --> SK[scikit-learn: compare models on spatial blocks and held-out years]
  SK -- chosen settings --> RF
  T --> RF
  C --> R[Ranking with reasons] --> O[Web map, KML, Excel list, Arabic field cards]
```

1. **Rainfall** (CHIRPS v3, checked against ERA5-Land, CHIRPS v2.0 and the SPI) picks the drought
   seasons: below 75% of the 1991/92-2020/21 average. That gives one wet label year (2019) and two
   drought years (2021, 2025).
2. **Features** for every 10 m pixel and agricultural year: monthly greenness (NDVI) and moisture
   (NDMI), phenology (peak, how long it stays green, summer greenness), Sentinel-1 radar by
   season, and how wet the season was. AlphaEarth embeddings are tested as an alternative.
3. **Labels**: about 400 sites, each labeled for winter and summer in the three label years,
   following the team's labeling rules. Every tenth site is labeled twice, blind.
4. **Models** are compared on the same rows and folds: an NDVI rule, Random Forest, XGBoost and an
   AlphaEarth classifier. Scores come from ~10 km spatial blocks and from held-out years, and once,
   at the end, from Tal Tamer, which is never used for training. The same run checks that the score
   holds with 5 and 20 km blocks, that the model's confidence is calibrated, and that it does not
   lean on the season's rain.
5. **Maps**: the chosen Random Forest is retrained inside Earth Engine on the same table and draws
   winter and summer maps for 2017-2026. Years without labels are checked three ways: the label
   years must cover their conditions, mapped areas must follow the rain, and a blind, stratified
   spot check scores the 2026 map with 95% intervals.
6. **Water-source groups** from rivers that actually held water that season (Sentinel-2 water
   index, OpenStreetMap, JRC Global Surface Water).
7. **Ranking** on a 1 km grid. The score is a weighted sum of percentile ranks, so each part's
   contribution is exact and becomes the cell's stated reasons. A sensitivity test shows which
   cells stay on top whatever the weights.
8. **Product**: an Earth Engine web map with a *drought lens* (the same fields in a wet and a dry
   year, side by side, at full 10 m detail), where clicking any spot draws its greenness through
   both years. Plus a ranked Excel list, a Google Earth file, printable Arabic field cards, and a
   static backup copy of the map that opens in any browser.

All the analysis and modelling is Python: Earth Engine through its Python API, pandas and
scikit-learn, matplotlib for the figures. The two screens people click on, the web map and the
labeling helper, are small Earth Engine Apps in JavaScript, because only JavaScript runs inside
Earth Engine's own apps. They display results; they compute nothing the model uses.

## Run it

Everything runs on free accounts: Google Earth Engine (non-commercial), Google Drive and, for the
notebooks, Google Colab. No GitHub account is needed.

**On a laptop**, unzip the code and:

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[models,outputs,dev]"
earthengine authenticate
pytest -q                                            # 87 passed
```

**In Colab**, put `WellWatch-Syria-code.zip` in the `WellWatch` folder of your Google Drive, and
open the notebooks from Drive in order. The first cell of each unzips and installs the code.

| Notebook | Owner | Produces |
|---|---|---|
| [01_rainfall](notebooks/01_rainfall.ipynb) | Baraa | season rainfall, drought years, rainfall figure |
| [02_sites_and_labels](notebooks/02_sites_and_labels.ipynb) | Amjad, everyone labels | candidate sites, labeling sheets, label checks, agreement |
| [03_features_and_water](notebooks/03_features_and_water.ipynb) | Bayan | health check, water-source groups, training table |
| [04_eda](notebooks/04_eda.ipynb) | Ahmad | EDA figures and insights |
| [05_models](notebooks/05_models.ipynb) | Bayan | model comparison, tuning, SHAP, Earth Engine check, final test |
| [06_maps_and_hotspots](notebooks/06_maps_and_hotspots.ipynb) | Ahmad, Bayan, Baraa | season maps, ranking, partner files, the web map |

The same steps are commands. Exports land in the `WellWatch` folder of your Google Drive; copy
the CSV files into `data/` before the offline steps.

```bash
wellwatch check --area pilot                      # is the data there, and does it look right?
wellwatch rainfall --wait                         # -> rainfall_totals.csv
wellwatch drought data/rainfall_totals.csv        # drought seasons judged three ways
wellwatch sites --wait                            # -> sites_candidates.csv
wellwatch sheet data/sites_candidates.csv         # labeling sheets, split between the team
wellwatch push-sites data/labels/label_sheet.csv  # sites for the labeling helper
wellwatch labels data/labels/labels.csv --second data/labels/labels_second.csv
wellwatch water                                   # water-source groups, every season
wellwatch table data/labels/labels.csv --wait     # -> training_table.csv
wellwatch evaluate data/training_table.csv        # model comparison in reports/
wellwatch maps                                    # season maps 2017-2026
wellwatch site-features data/labels/label_sheet.csv --wait               # inputs at every site, every year
wellwatch years-check data/site_features.csv data/training_table.csv     # do the label years cover them?
wellwatch areas --wait                            # -> class_areas.csv
wellwatch areas-check data/class_areas.csv data/rainfall_totals.csv   # do areas follow the rain?
wellwatch spotcheck --year 2026 --wait            # blind spot check of an unlabeled year, then
wellwatch spotcheck-sheet data/spotcheck_2026_sample.csv              #   sheet + key, label, and
wellwatch spotcheck-score data/spotcheck/spotcheck_2026_sheet.csv data/spotcheck/spotcheck_2026_key.csv
wellwatch cells --wait                            # -> cell_stats.csv
wellwatch rank data/cell_stats.csv data/rainfall_totals.csv
wellwatch publish outputs/hotspots_ranked.csv     # data behind the web map
wellwatch webmap outputs/hotspots_ranked.csv data/rainfall_totals.csv   # optional static backup
```

The web map is [app/wellwatch_app.js](app/wellwatch_app.js);
the labeling tool is [app/label_helper.js](app/label_helper.js).

## Repository

```text
configs/hasakeh.yaml   every place, year and threshold for a region; the code reads nothing else
src/wellwatch/         the pipeline
  seasons.py           the agricultural calendar (October to September)
  imagery.py           cloud-masked Sentinel-2, Sentinel-1
  features.py          the feature image: one definition for training and mapping
  rainfall.py          season totals, drought years, SPI
  water.py             water-source groups
  sites.py, labels.py  where to label, the labeling sheets, label checks
  models.py            the NDVI rule and the candidate models
  evaluation.py        spatial blocks, held-out years, the final test, calibration, ablation
  mapping.py           Earth Engine training and season maps
  yearcheck.py         years without labels: coverage, areas against rain, the stratified spot check
  hotspots.py          1 km statistics and the ranking
  deliver.py           Excel, KML and Arabic field cards
  webmap.py            a static backup of the web map (one page, opens in any browser)
  plots.py             the report figures
  gee.py, cli.py       Earth Engine session and exports; the command line
app/                   the web map and the labeling helper (Earth Engine Apps, JavaScript)
notebooks/             one Colab notebook per role
tests/                 run with `pytest`; Earth Engine graphs are built offline
docs/                  submitted documents and the final presentation
```

`pytest` runs without an Earth Engine account: the pure-Python parts run on synthetic data, and
every Earth Engine step is assembled offline against the client's bundled API list, which
catches wrong method or argument names before they cost an export. Run it before sharing a
changed copy of the code.

## Beyond Al-Hasakeh

Nothing in the code is specific to Al-Hasakeh. A new region needs a copy of
`configs/hasakeh.yaml` with its own boxes, label years and asset folder, and a few hundred labels
there; other Syrian basins where farmers pump groundwater, such as the Orontes around Hama, can be
added the same way.

## Next

- **Water volumes.** FAO WaPOR evapotranspiration over the irrigated fields gives a first estimate
  of how much water each hotspot uses.
- **Ground subsidence.** Heavy pumping can make the ground sink. Sentinel-1 InSAR over the top cells
  would be independent evidence of groundwater stress.
- **Sub-districts.** District names come from FAO GAUL; sub-district summaries need the OCHA
  administrative boundaries uploaded as an asset.
- **Partner checks.** Every visit to a High cell, confirmed or not, becomes a label and a test of
  the ranking.

## Data

| Dataset | Used for |
|---|---|
| Sentinel-2 surface reflectance and Level-1C, with Cloud Score+ | monthly greenness and moisture, water detection |
| Sentinel-1 GRD | radar backscatter by season |
| Google AlphaEarth satellite embeddings | alternative features for few labels |
| CHIRPS v3 daily (v2.0 alongside, to 2024/25) | season rainfall, drought years, rain anomaly feature |
| ERA5-Land monthly | independent rainfall check, summer temperature |
| JRC Global Surface Water, OpenStreetMap waterways (Geofabrik) | water-source groups |
| ESA WorldCover 2021 | sampling strata, cropland share per cell |
| ESA WorldCereal 2021 | consistency check of the 2021 irrigation map |
| REACH Tal Tamer water survey (2024-2025) | ground evidence on water sources; qualitative check |

All are open; their terms are on each dataset's catalog page.

## Team

FTL Syria 2026, AI for Climate, Team 2

Submitted documents are in [docs/submissions](docs/submissions).
