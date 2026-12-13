"""
02c_compare_sites.py
--------------------
PURPOSE
    Test whether our layers can tell a CLEAN meadow from a meadow covered in
    DOWNED TREES. k-means put both in the "open ground" cluster, so the
    question is whether lidar roughness (or slope) separates them.

HOW IT WORKS (plain language)
    1. You draw a few polygons on geojson.io around sites you know, each with a
       "name" property (e.g. deadfall_meadow, clean_meadow, runway).
    2. For each polygon we cut out ("mask") the pixels inside it from the
       terrain and cluster rasters.
    3. We report summary statistics for each site:
         - median and 90th-percentile roughness (cm): the 90th percentile shows
           the worst bumps, which is what matters for a landing
         - percent of pixels rougher than 10 cm
         - median slope
         - percent of pixels k-means called open ground
    4. A figure shows the photo and roughness side by side for each site.

HOW TO RUN
    python scripts/02c_compare_sites.py

INPUT
    data/aoi/benchmark_test_sites.geojson  (polygons with a "name" property)

OUTPUT
    outputs/tables/benchmark_site_comparison.csv
    outputs/figures/benchmark_site_comparison.png

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

AREA = "benchmark"
OPEN_GROUND_CLUSTERS = config.CLUSTER_GROUPS[AREA]["open_ground"]


def cut_out(path, geometry, band=1):
    """Return the pixels of one band inside a polygon (NaN outside), plus its window's transform."""
    with rasterio.open(path) as src:
        data, transform = mask(src, [geometry], crop=True, filled=False, indexes=band)
    return np.ma.filled(data.astype("float32"), np.nan), transform


def main():
    sites = gpd.read_file(config.AOI_DIR / "benchmark_test_sites.geojson")
    # Accept the label column whether it was saved as "name", "Name", or "NAME".
    name_column = next((c for c in sites.columns if c.lower() == "name"), None)
    if name_column is None:
        raise KeyError("Each polygon needs a 'name' property (e.g. deadfall_meadow).")
    sites = sites.rename(columns={name_column: "name"})
    with rasterio.open(config.DATA_PROCESSED / f"{AREA}_terrain.tif") as src:
        sites = sites.to_crs(src.crs)          # polygons into the raster's map projection

    terrain = config.DATA_PROCESSED / f"{AREA}_terrain.tif"
    clusters_path = config.DATA_PROCESSED / f"{AREA}_clusters.tif"
    naip = config.DATA_RAW / f"{AREA}_naip.tif"

    rows, crops = [], []
    for _, site in sites.iterrows():
        rough_cm, _ = cut_out(terrain, site.geometry, band=2)
        rough_cm *= 100
        slope, _ = cut_out(terrain, site.geometry, band=1)
        clusters, _ = cut_out(clusters_path, site.geometry)
        inside = ~np.isnan(rough_cm)
        rows.append({
            "site": site["name"],
            "pixels": int(inside.sum()),
            "roughness_median_cm": round(float(np.nanmedian(rough_cm)), 1),
            "roughness_p90_cm": round(float(np.nanpercentile(rough_cm, 90)), 1),
            "pct_rougher_than_10cm": round(float(100 * np.nanmean(rough_cm[inside] > 10)), 1),
            "slope_median_deg": round(float(np.nanmedian(slope)), 1),
            "pct_open_ground_cluster": round(float(100 * np.isin(clusters[inside], OPEN_GROUND_CLUSTERS).mean()), 1),
        })
        # Photo crop for the figure (bands 1-3 = red, green, blue).
        with rasterio.open(naip) as src:
            rgb, _ = mask(src, [site.geometry], crop=True, indexes=[1, 2, 3])
        crops.append((site["name"], np.moveaxis(rgb, 0, -1), rough_cm))

    table = pd.DataFrame(rows)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.TABLES / f"{AREA}_site_comparison.csv", index=False)
    print(table.to_string(index=False))

    fig, axes = plt.subplots(len(crops), 2, figsize=(9, 4 * len(crops)), squeeze=False,
                             constrained_layout=True)
    for row, (name, rgb, rough_cm) in zip(axes, crops):
        row[0].imshow(rgb)
        row[0].set_title(f"{name}: photo")
        image = row[1].imshow(rough_cm, cmap="viridis", vmin=0, vmax=30)
        row[1].set_title(f"{name}: roughness (cm)")
        fig.colorbar(image, ax=row[1], shrink=0.8)
        for ax in row:
            ax.axis("off")
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{AREA}_site_comparison.png", dpi=150)
    print("\nSaved table and figure.")


if __name__ == "__main__":
    main()
