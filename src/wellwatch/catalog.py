"""Earth Engine datasets used by WellWatch. If an id changes in the catalog, fix it here."""

S2_SR = "COPERNICUS/S2_SR_HARMONIZED"
S2_TOA = "COPERNICUS/S2_HARMONIZED"  # Level-1C; fills months before surface reflectance exists here
CLOUD_SCORE_PLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
S1_GRD = "COPERNICUS/S1_GRD"
ALPHAEARTH = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"

# CHIRPS v3, for every season. The concept note named v2.0, but the Earth Engine copy of
# v2.0 ends in February 2026, so it cannot give the 2025/26 season, and the Climate Hazards
# Center stops making v2 after 2026. Pentads (5-day totals, aligned to month ends) start in
# 1981, so they cover the 1991/92 baseline; the daily "sat" product starts only in 1998. Season
# totals are the same in every v3 product (checked to 0.1 mm), and pentads are
# five times fewer images to sum. Same 'precipitation' band, same grid.
CHIRPS = "UCSB-CHC/CHIRPS/V3/PENTAD"
# v2.0 is still exported next to v3 for the seasons it covers, to show that the switch
# leaves the drought years as they were.
CHIRPS_V2_DAILY = "UCSB-CHG/CHIRPS/DAILY"
CHIRPS_V2_LAST_SEASON = 2025
ERA5_LAND_MONTHLY = "ECMWF/ERA5_LAND/MONTHLY_AGGR"

JRC_WATER = "JRC/GSW1_4/GlobalSurfaceWater"
WORLDCOVER = "ESA/WorldCover/v200"
WORLDCEREAL = "ESA/WorldCereal/2021/MODELS/v100"
GAUL_COUNTRIES = "FAO/GAUL/2015/level0"
GAUL_DISTRICTS = "FAO/GAUL/2015/level2"  # sub-districts need OCHA boundaries, uploaded by hand

WORLDCOVER_CROPLAND = 40
WORLDCOVER_OPEN = (30, 60)  # grassland, bare or sparse: where fallow and abandoned fields hide
