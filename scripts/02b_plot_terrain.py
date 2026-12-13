"""
02b_plot_terrain.py
-------------------
PURPOSE
    A four-panel figure to check the inputs by eye and to use in the report
    and slides: aerial photo, shaded relief, slope, and roughness.

HOW IT WORKS (plain language)
    - Shaded relief ("hillshade") lights the DEM from the northwest, like the
      sun at an angle, so ridges and gullies are easy to see.
    - Slope is colored so everything above the 15-degree limit stands out.
    - Roughness is shown in centimeters; smooth surfaces such as a runway or
      a flat meadow should look dark.
    - For Benchmark, the runway centerline is drawn on every panel.

HOW TO RUN
    python scripts/02b_plot_terrain.py              (Benchmark)
    python scripts/02b_plot_terrain.py southfork

OUTPUT
    outputs/figures/<area>_terrain_panels.png

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LightSource
from rasterio.plot import plotting_extent
from rasterio.warp import transform as transform_points

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config


def stretch(band):
    """Brighten a photo band: map its 2nd-98th percentile to the full 0-1 range."""
    lo, hi = np.nanpercentile(band[band > 0], (2, 98))
    return np.clip((band - lo) / (hi - lo), 0, 1)


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "benchmark"
    step = 1 if area == "benchmark" else 4      # plot every Nth pixel for big areas (faster)

    with rasterio.open(config.DATA_RAW / f"{area}_dem.tif") as src:
        dem = src.read(1, masked=True).filled(np.nan)[::step, ::step]
        extent = plotting_extent(src)
        crs = src.crs
        pixel = src.res[0] * step
    with rasterio.open(config.DATA_RAW / f"{area}_naip.tif") as src:
        rgb = np.dstack([stretch(src.read(b).astype("float32")[::step, ::step]) for b in (1, 2, 3)])
    with rasterio.open(config.DATA_PROCESSED / f"{area}_terrain.tif") as src:
        slope = src.read(1)[::step, ::step]
        rough_cm = src.read(2)[::step, ::step] * 100

    hillshade = LightSource(azdeg=315, altdeg=45).hillshade(
        np.nan_to_num(dem, nan=np.nanmean(dem)), vert_exag=2, dx=pixel, dy=pixel)

    fig, axes = plt.subplots(2, 2, figsize=(12, 11), constrained_layout=True)
    panels = [
        (axes[0, 0], rgb, None, None, "NAIP aerial photo (2025)"),
        (axes[0, 1], hillshade, "gray", None, "Shaded relief from 1 m lidar DEM"),
        (axes[1, 0], slope, "magma_r", (0, 30), f"Slope (degrees); limit = {config.MAX_SLOPE_DEG} deg"),
        (axes[1, 1], rough_cm, "viridis", (0, 30), "Surface roughness (cm)"),
    ]
    for ax, data, cmap, limits, title in panels:
        kwargs = {"extent": extent, "interpolation": "nearest"}
        if cmap:
            kwargs["cmap"] = cmap
        if limits:
            kwargs["vmin"], kwargs["vmax"] = limits
        image = ax.imshow(data, **kwargs)
        if limits:
            fig.colorbar(image, ax=ax, shrink=0.8)
        ax.set_title(title)
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        ax.ticklabel_format(style="plain")
        ax.tick_params(labelsize=8)

    # Outline the slope limit on the slope panel.
    axes[1, 0].contour(slope, levels=[config.MAX_SLOPE_DEG], colors="cyan", linewidths=0.5,
                       extent=extent, origin="upper")

    if area == "benchmark":
        ends = config.BENCHMARK_RUNWAY_ENDS.values()
        xs, ys = transform_points("EPSG:4326", crs, [e["lon"] for e in ends], [e["lat"] for e in ends])
        for ax in axes.ravel():
            ax.plot(xs, ys, color="red", linewidth=1.2, label="Runway 12/30 centerline (FAA)")
        axes[0, 0].legend(loc="lower left", fontsize=8)

    fig.suptitle(f"{area.title()}: inputs for landing-site analysis", fontsize=14)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    out = config.FIGURES / f"{area}_terrain_panels.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
