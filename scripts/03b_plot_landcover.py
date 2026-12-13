"""
03b_plot_landcover.py
---------------------
PURPOSE
    Show the k-means clusters next to the aerial photo so we can name each
    cluster (trees, meadow, gravel, pavement, water, shadow...), plus the
    elbow chart used to choose the number of clusters.

HOW TO RUN
    python scripts/03b_plot_landcover.py              (Benchmark)

OUTPUT
    outputs/figures/<area>_clusters.png
    outputs/figures/<area>_kmeans_elbow.png

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.plot import plotting_extent

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

# Distinct colors for up to 10 clusters (colorblind-friendly "tab10" palette).
COLORS = plt.get_cmap("tab10").colors


def stretch(band):
    lo, hi = np.nanpercentile(band[band > 0], (2, 98))
    return np.clip((band - lo) / (hi - lo), 0, 1)


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "benchmark"
    step = 1 if area == "benchmark" else 4

    with rasterio.open(config.DATA_RAW / f"{area}_naip.tif") as src:
        rgb = np.dstack([stretch(src.read(b).astype("float32")[::step, ::step]) for b in (1, 2, 3)])
        extent = plotting_extent(src)
    with rasterio.open(config.DATA_PROCESSED / f"{area}_clusters.tif") as src:
        clusters = src.read(1)[::step, ::step].astype("float32")
    clusters[clusters == 255] = np.nan

    summary = pd.read_csv(config.TABLES / f"{area}_cluster_summary.csv", index_col="cluster")
    k = config.N_CLUSTERS
    names = config.CLUSTER_NAMES.get(area, {})

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    axes[0].imshow(rgb, extent=extent)
    axes[0].set_title("NAIP aerial photo (2025)")
    axes[1].imshow(clusters, cmap=ListedColormap(COLORS[:k]), vmin=-0.5, vmax=k - 0.5,
                   extent=extent, interpolation="nearest")
    axes[1].set_title(f"k-means clusters (k = {k})")
    handles = [Patch(color=COLORS[c],
                     label=f"{c}: {names.get(c, 'unnamed')} (NDVI {summary.loc[c, 'ndvi']:.2f}, "
                           f"{summary.loc[c, 'percent_of_area']:.0f}%)")
               for c in range(k)]
    axes[1].legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.9)
    for ax in axes:
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        ax.ticklabel_format(style="plain")
        ax.tick_params(labelsize=8)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{area}_clusters.png", dpi=150)

    elbow = pd.read_csv(config.TABLES / f"{area}_kmeans_elbow.csv")
    fig2, ax2 = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax2.plot(elbow["k"], elbow["inertia"], marker="o")
    ax2.axvline(k, color="gray", linestyle="--", label=f"chosen k = {k}")
    ax2.set_xlabel("Number of clusters (k)")
    ax2.set_ylabel("Inertia (lower = tighter clusters)")
    ax2.set_title("Choosing k: elbow method")
    ax2.legend()
    fig2.savefig(config.FIGURES / f"{area}_kmeans_elbow.png", dpi=150)
    print("Saved cluster map and elbow chart to outputs/figures/")


if __name__ == "__main__":
    main()
