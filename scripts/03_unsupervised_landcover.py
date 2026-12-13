"""
03_unsupervised_landcover.py
----------------------------
PURPOSE
    Make a high-resolution land cover map from the NAIP photo WITHOUT any
    training labels (unsupervised classification), using k-means clustering.
    This replaces 30 m / 10 m land cover products, which are too coarse to
    tell whether a 300 ft strip is clear of trees.

HOW IT WORKS (plain language)
    1. For every pixel, build a short list of numbers ("features"):
         red, green, blue, near-infrared   - the photo's four bands
         NDVI                              - vegetation index: (NIR - red) / (NIR + red).
                                             Healthy plants reflect lots of near-infrared,
                                             so trees and grass score high; rock, gravel,
                                             and pavement score low.
         texture                           - how much near-infrared brightness varies in a
                                             5 m window. Tree crowns with shadows between
                                             them are "busy"; meadows and gravel are smooth.
    2. Standardize the features (StandardScaler) so each one counts equally,
       regardless of its units.
    3. k-means groups pixels into k clusters. It repeatedly
         a) places k "centers" in feature space,
         b) assigns every pixel to its nearest center,
         c) moves each center to the average of its pixels,
       until the centers stop moving. Pixels in a cluster look alike.
    4. k-means does not know what the clusters ARE. We name them afterward
       by looking at their average NDVI, brightness, and texture, and at the map.
    5. To choose k, we try k = 3 to 10 and record the "inertia" (how tightly
       pixels sit around their centers). Where adding clusters stops helping
       much (the "elbow"), more clusters aren't worth it.

    Fitting uses a random sample of 200,000 pixels (fast); the fitted model
    then labels every pixel in chunks (keeps memory low for big areas).

HOW TO RUN
    python scripts/03_unsupervised_landcover.py              (Benchmark)
    python scripts/03_unsupervised_landcover.py southfork

OUTPUT
    data/processed/<area>_clusters.tif          cluster number for each pixel
    outputs/tables/<area>_cluster_summary.csv   average features per cluster (to name them)
    outputs/tables/<area>_kmeans_elbow.csv      inertia for k = 3..10
    models/<area>_kmeans.joblib                 the fitted model and scaler

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
import terrain_tools as tt

FEATURE_NAMES = ["red", "green", "blue", "nir", "ndvi", "texture"]


def build_features(naip, pixel_size):
    """Stack the per-pixel features into a (pixels x features) table."""
    red, green, blue, nir = (naip[i].astype("float32") for i in range(4))
    ndvi = (nir - red) / np.maximum(nir + red, 1)          # avoid dividing by zero
    window = int(round(config.TEXTURE_WINDOW_M / pixel_size))
    if window % 2 == 0:
        window += 1
    texture = tt.local_std(nir, window)
    stack = np.stack([red, green, blue, nir, ndvi, texture])   # shape: (6, rows, cols)
    valid = naip[0] > 0                                       # 0 = no photo
    return stack, valid


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "benchmark"
    pixel = config.PIXEL_SIZE_M[area]
    rng = np.random.default_rng(config.RANDOM_SEED)

    with rasterio.open(config.DATA_RAW / f"{area}_naip.tif") as src:
        naip = src.read()
        profile = src.profile

    stack, valid = build_features(naip, pixel)
    n_features, rows, cols = stack.shape
    table = stack.reshape(n_features, -1).T          # one row per pixel, one column per feature
    valid_flat = valid.ravel()
    valid_index = np.flatnonzero(valid_flat)
    print(f"{valid_index.size:,} pixels with photo data")

    # 1. Random sample for fitting.
    sample_index = rng.choice(valid_index, size=min(config.KMEANS_SAMPLE, valid_index.size), replace=False)
    scaler = StandardScaler().fit(table[sample_index])
    sample = scaler.transform(table[sample_index])

    # 2. Elbow check: how much does each extra cluster help?
    elbow = []
    for k in range(3, 11):
        model = KMeans(n_clusters=k, n_init=4, random_state=config.RANDOM_SEED).fit(sample)
        elbow.append({"k": k, "inertia": model.inertia_})
        print(f"  k = {k:2d}  inertia = {model.inertia_:,.0f}")
    config.TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(elbow).to_csv(config.TABLES / f"{area}_kmeans_elbow.csv", index=False)

    # 3. Final model with the chosen k.
    k = config.N_CLUSTERS
    model = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_SEED).fit(sample)

    # 4. Label every pixel, a million at a time.
    labels = np.full(rows * cols, 255, dtype="uint8")   # 255 = no data
    for start in range(0, valid_index.size, 1_000_000):
        chunk = valid_index[start:start + 1_000_000]
        labels[chunk] = model.predict(scaler.transform(table[chunk]))
    labels = labels.reshape(rows, cols)

    # 5. Average features per cluster, to help us name them.
    summary = pd.DataFrame(table[sample_index], columns=FEATURE_NAMES)
    summary["cluster"] = model.predict(sample)
    summary = summary.groupby("cluster").mean().round(3)
    counts = np.bincount(labels[labels != 255].ravel(), minlength=k)
    summary["percent_of_area"] = (100 * counts / counts.sum()).round(1)
    summary = summary.sort_values("ndvi")
    summary.to_csv(config.TABLES / f"{area}_cluster_summary.csv")
    print(f"\nCluster summary (k = {k}), sorted from least to most vegetated:")
    print(summary.to_string())

    # 6. Save the map and the model.
    out_profile = profile.copy()
    out_profile.update(count=1, dtype="uint8", nodata=255, compress="deflate")
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    with rasterio.open(config.DATA_PROCESSED / f"{area}_clusters.tif", "w", **out_profile) as dst:
        dst.write(labels, 1)
    config.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": model, "features": FEATURE_NAMES},
                config.MODELS / f"{area}_kmeans.joblib")
    print(f"\nSaved {area}_clusters.tif and the fitted model.")


if __name__ == "__main__":
    main()
