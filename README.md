# Emergency Backcountry Landing Sites in the Bob Marshall Wilderness

GPHY 471 Final Project, Wheeler Feer

This project uses lidar elevation, lidar vegetation height, and aerial imagery to find
areas where a single-engine aircraft could make a survivable forced landing: a straight
corridor of at least **300 ft**, sloping no more than **15° along** the landing direction and
**7° across** it, clear of trees and rough ground.

- **Pilot site:** Benchmark airstrip (3U7), a known runway used to test the method
- **Study area:** South Fork Flathead River above the White River confluence

## Setup

```bash
conda env create -f environment.yml
conda activate bob-landing
```

## Run order

| Script | What it does |
|---|---|
| `scripts/00_check_coverage.py` | Checks which Planetary Computer datasets cover the study areas |
| `scripts/00b_check_usgs_1m.py` | Checks USGS for 1 m lidar DEMs and point clouds over the study areas |
| `scripts/01_get_data.py` | Downloads the lidar DEM and NAIP photo for an area, aligned pixel-for-pixel (`benchmark` or `southfork`) |
| `scripts/02_terrain_features.py` | Computes slope and roughness; checks the DEM against FAA runway data at Benchmark |
| `scripts/02b_plot_terrain.py` | Four-panel figure: photo, shaded relief, slope, roughness |
| `scripts/02c_compare_sites.py` | Compares roughness, slope and land cover at hand-drawn test sites (e.g., clean vs. deadfall meadow) |
| `scripts/03_unsupervised_landcover.py` | k-means land cover from NAIP (unsupervised classification) |
| `scripts/03b_plot_landcover.py` | Cluster map next to the photo, and the elbow chart |
| `scripts/04_corridors_rules.py` | Rule-based model: finds 300 ft corridors meeting slope, roughness and tree rules in 18 directions |
| `scripts/04b_plot_corridors.py` | Map of corridors over the photo, colored by number of working directions |
| `scripts/05_train_random_forest.py` | Supervised model: trains a Random Forest on the pilot's Safe/Unsafe polygons; spatial cross-validation; compares with the rule-based model |
| `scripts/05b_plot_accuracy.py` | Confusion matrices, precision-recall curve, feature importance |
| `scripts/05c_cluster_check.py` | Diagnostic: which k-means clusters fall inside the Safe/Unsafe polygons |
| `scripts/06_predict_and_compare.py` | Maps the Random Forest over the study area, finds its corridors, compares with the rule-based corridors |
| `scripts/07_interactive_map.py` | Interactive web map (open in a browser): both models' corridors and the training polygons |
| *(more scripts added as the project is built)* | |

All settings (paths, study areas, slope and length limits) are in `config.py`.

## Repository layout

```
config.py          settings shared by every script
terrain_tools.py   terrain math (slope, roughness, corridor finder) used by the scripts
features.py        per-pixel features shared by the Random Forest scripts
environment.yml    Python packages needed
scripts/           numbered scripts, run in order
data/aoi/          hand-drawn study-area outline
data/raw/          downloaded data (created by the scripts, not stored in GitHub)
data/processed/    intermediate rasters (created by the scripts)
models/            fitted models (k-means; the Random Forest file is recreated by script 05 and not stored in GitHub)
outputs/           figures and tables for the report
```

## Data sources

- USGS 3D Elevation Program (3DEP) lidar products, accessed through the Microsoft
  Planetary Computer STAC API
- USDA National Agriculture Imagery Program (NAIP), accessed the same way

## Code citation

Portions of this code were written with assistance from Claude (Anthropic, 2026),
a large language model. All code was reviewed, run, and explained by the author.
