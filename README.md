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
| `scripts/01_get_data.py` | Downloads the 1 m DEM and NAIP photo for an area, aligned pixel-for-pixel (`benchmark` or `southfork`) |
| *(more scripts added as the project is built)* | |

All settings (paths, study areas, slope and length limits) are in `config.py`.

## Repository layout

```
config.py          settings shared by every script
environment.yml    Python packages needed
scripts/           numbered scripts, run in order
data/aoi/          hand-drawn study-area outline
data/raw/          downloaded data (created by the scripts, not stored in GitHub)
data/processed/    intermediate rasters (created by the scripts)
outputs/           figures and tables for the report
```

## Data sources

- USGS 3D Elevation Program (3DEP) lidar products, accessed through the Microsoft
  Planetary Computer STAC API
- USDA National Agriculture Imagery Program (NAIP), accessed the same way

## Code citation

Portions of this code were written with assistance from Claude (Anthropic, 2026),
a large language model. All code was reviewed, run, and explained by the author.
