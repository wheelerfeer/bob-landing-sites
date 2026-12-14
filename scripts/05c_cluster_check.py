"""
05c_cluster_check.py
--------------------
PURPOSE
    Diagnose WHY the rule-based model approved timber polygons. The rule-based
    model only knows about trees through the k-means clusters, so we ask:
    inside the pilot's labeled polygons, which clusters actually occur?

HOW IT WORKS (plain language)
    Burn the training polygons onto the cluster raster and count, for Safe and
    for Unsafe polygons (and for each polygon), what percent of pixels fall in
    each cluster. If "timber" polygons are mostly a cluster we called open
    ground, the cluster grouping in config.py is wrong for this area.

HOW TO RUN
    python scripts/05c_cluster_check.py

OUTPUT
    outputs/tables/southfork_cluster_by_polygon.csv

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "southfork"
    with rasterio.open(config.DATA_PROCESSED / f"{area}_clusters.tif") as src:
        clusters = src.read(1)
        transform, crs = src.transform, src.crs

    polygons = gpd.read_file(config.AOI_DIR / f"training_{area}.geojson").to_crs(crs)
    lower = {c.lower(): c for c in polygons.columns}
    polygons = polygons.rename(columns={lower["name"]: "name", lower["label"]: "label"})
    polygons["label"] = polygons["label"].str.strip().str.title()
    burned = rasterize(((g, i + 1) for i, g in enumerate(polygons.geometry)),
                       out_shape=clusters.shape, transform=transform, fill=0, dtype="int32")

    inside = burned > 0
    table = pd.DataFrame({"polygon": burned[inside] - 1, "cluster": clusters[inside]})
    table = table[table.cluster != 255]
    table["label"] = polygons["label"].values[table.polygon]
    table["name"] = polygons["name"].values[table.polygon]

    names = config.CLUSTER_NAMES[area]
    by_label = pd.crosstab(table.label, table.cluster, normalize="index").mul(100).round(1)
    by_label.columns = [f"{c}: {names.get(c, '?')}" for c in by_label.columns]
    print("Percent of pixels in each cluster, by label:")
    print(by_label.T.to_string())

    by_polygon = pd.crosstab([table.name, table.label], table.cluster, normalize="index").mul(100).round(0)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    by_polygon.to_csv(config.TABLES / f"{area}_cluster_by_polygon.csv")
    print("\nUnsafe polygons whose pixels are mostly NOT in a timber cluster:")
    timber = config.CLUSTER_GROUPS[area]["dense_timber"] + config.CLUSTER_GROUPS[area]["sparse_trees"]
    unsafe = by_polygon.xs("Unsafe", level="label")
    share_timber = unsafe[[c for c in unsafe.columns if c in timber]].sum(axis=1)
    print(unsafe[share_timber < 50].to_string())


if __name__ == "__main__":
    main()
