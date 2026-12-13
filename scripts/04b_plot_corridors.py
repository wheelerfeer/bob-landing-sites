"""
04b_plot_corridors.py
---------------------
PURPOSE
    Map the rule-based landing corridors on top of the aerial photo, colored
    by how many directions work (more directions = more options for wind).

HOW TO RUN
    python scripts/04b_plot_corridors.py              (Benchmark)

OUTPUT
    outputs/figures/<area>_corridors_rules.png

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.plot import plotting_extent
from rasterio.warp import transform as transform_points

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config


def stretch(band):
    lo, hi = np.nanpercentile(band[band > 0], (2, 98))
    return np.clip((band - lo) / (hi - lo), 0, 1)


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "benchmark"
    step = 1 if area == "benchmark" else 4

    with rasterio.open(config.DATA_RAW / f"{area}_naip.tif") as src:
        rgb = np.dstack([stretch(src.read(b).astype("float32")[::step, ::step]) for b in (1, 2, 3)])
        extent = plotting_extent(src)
        crs = src.crs
    with rasterio.open(config.DATA_PROCESSED / f"{area}_corridors_rules.tif") as src:
        n_headings = src.read(1)[::step, ::step].astype("float32")
    n_headings[n_headings == 0] = np.nan            # transparent where no corridor fits

    fig, ax = plt.subplots(figsize=(10, 9), constrained_layout=True)
    ax.imshow(rgb * 0.75, extent=extent)            # slightly darkened so the overlay stands out
    image = ax.imshow(n_headings, extent=extent, cmap="plasma", vmin=1,
                      vmax=180 // config.HEADING_STEP_DEG, interpolation="nearest")
    fig.colorbar(image, ax=ax, shrink=0.7, label="Number of working directions")

    if area == "benchmark":
        ends = config.BENCHMARK_RUNWAY_ENDS.values()
        xs, ys = transform_points("EPSG:4326", crs, [e["lon"] for e in ends], [e["lat"] for e in ends])
        ax.plot(xs, ys, color="cyan", linewidth=1, linestyle="--", label="Runway centerline (FAA)")
        ax.legend(loc="lower left")

    ax.set_title(f"{area.title()}: 300 ft landing corridors (rule-based model)\n"
                 f"slope <= {config.MAX_SLOPE_DEG} deg along, <= {config.MAX_CROSS_SLOPE_DEG} deg across, "
                 f"roughness <= {config.MAX_ROUGHNESS_CM:.0f} cm, tree cover <= "
                 f"{config.MAX_TREE_FRACTION:.0%}")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(style="plain")
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    out = config.FIGURES / f"{area}_corridors_rules.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
