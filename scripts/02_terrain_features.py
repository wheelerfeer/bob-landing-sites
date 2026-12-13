"""
02_terrain_features.py
----------------------
PURPOSE
    Turn the raw elevation model into terrain measurements that matter for a
    forced landing:
      - slope      (degrees)  how steep the big shape of the land is
      - roughness  (meters)   how bumpy the surface is at small scale
      - east/north rise       saved so later scripts can get the slope along
                              and across any landing direction
    For Benchmark, it also checks the DEM against the FAA's published runway
    elevations. This is our first accuracy check.

HOW IT WORKS (plain language)
    1. Load the DEM (a grid of elevations, one per pixel).
    2. Fill any missing pixels with their nearest neighbor's value so the
       filters don't break, and remember where they were.
    3. Smooth the DEM to get the big shape; measure slope on that.
    4. Subtract the smooth version from the real one to isolate small bumps;
       measure roughness as their standard deviation in a 5 m window.
    5. Save everything as one multi-band GeoTIFF.
    The math itself is in terrain_tools.py (tested on surfaces with known slopes).

HOW TO RUN
    python scripts/02_terrain_features.py              (Benchmark)
    python scripts/02_terrain_features.py southfork

OUTPUT
    data/processed/<area>_terrain.tif   bands: slope_deg, roughness_m, dz_east, dz_north
    outputs/tables/benchmark_runway_check.csv   (Benchmark only)

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import transform as transform_points
from scipy import ndimage

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
import terrain_tools as tt

FT_TO_M = 0.3048


def load_dem(path):
    """Read the DEM and return (elevation array with NaN for missing, raster profile)."""
    with rasterio.open(path) as src:
        dem = src.read(1).astype("float32")
        if src.nodata is not None:
            dem[dem == src.nodata] = np.nan
        return dem, src.profile


def fill_missing(dem):
    """Replace NaN pixels with the value of the nearest real pixel.

    distance_transform_edt (SciPy) finds, for every missing pixel, the
    coordinates of the closest valid pixel; we copy that value over.
    """
    missing = np.isnan(dem)
    if not missing.any():
        return dem, missing
    nearest = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
    return dem[tuple(nearest)], missing


def runway_check(dem, slope, rough, profile):
    """Compare the DEM with FAA runway data and measure the runway surface."""
    ends = config.BENCHMARK_RUNWAY_ENDS
    names = list(ends)
    lons = [ends[n]["lon"] for n in names]
    lats = [ends[n]["lat"] for n in names]
    xs, ys = transform_points("EPSG:4326", profile["crs"], lons, lats)   # lon/lat -> map meters

    rows = []
    # 1. Elevation at each runway end vs. the published value.
    for name, x, y in zip(names, xs, ys):
        r, c = rowcol(profile["transform"], x, y)
        dem_m = float(dem[r, c])
        faa_m = ends[name]["elev_ft"] * FT_TO_M
        rows.append({"check": f"{name} elevation (m)", "published": round(faa_m, 2),
                     "dem": round(dem_m, 2), "difference": round(dem_m - faa_m, 2)})

    # 2. Average grade along the centerline, end to end.
    length_m = float(np.hypot(xs[1] - xs[0], ys[1] - ys[0]))
    faa_grade = (ends[names[1]]["elev_ft"] - ends[names[0]]["elev_ft"]) * FT_TO_M / length_m
    dem_grade = (rows[1]["dem"] - rows[0]["dem"]) / length_m
    rows.append({"check": "runway length between ends (m)", "published": round(6000 * FT_TO_M, 1),
                 "dem": round(length_m, 1), "difference": round(length_m - 6000 * FT_TO_M, 1)})
    rows.append({"check": "average grade (degrees)", "published": round(np.degrees(np.arctan(faa_grade)), 2),
                 "dem": round(np.degrees(np.arctan(dem_grade)), 2),
                 "difference": round(np.degrees(np.arctan(dem_grade)) - np.degrees(np.arctan(faa_grade)), 2)})

    # 3. Slope and roughness ON the runway vs. the whole pilot area.
    #    Runway pixels = pixels within half the runway width of the centerline.
    #    Each pixel's map coordinates come from the raster's transform:
    #    x = left edge + (column + 0.5) * pixel width, and the same for y with rows.
    tr = profile["transform"]
    height, width = dem.shape
    px_x = (tr.c + (np.arange(width) + 0.5) * tr.a)[np.newaxis, :]     # one row of x values
    px_y = (tr.f + (np.arange(height) + 0.5) * tr.e)[:, np.newaxis]    # one column of y values
    # Distance from each pixel to the centerline segment (point-to-segment formula).
    ax, ay, bx, by = xs[0], ys[0], xs[1], ys[1]
    t = ((px_x - ax) * (bx - ax) + (px_y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)
    t = np.clip(t, 0, 1)
    dist = np.hypot(px_x - (ax + t * (bx - ax)), px_y - (ay + t * (by - ay)))
    on_runway = dist <= config.RUNWAY_HALF_WIDTH_M

    for label, values in [("slope (deg)", slope), ("roughness (m)", rough)]:
        rows.append({"check": f"median {label} ON runway", "published": None,
                     "dem": round(float(np.nanmedian(values[on_runway])), 3), "difference": None})
        rows.append({"check": f"median {label} whole pilot area", "published": None,
                     "dem": round(float(np.nanmedian(values)), 3), "difference": None})
    np.save(config.DATA_PROCESSED / "benchmark_runway_mask.npy", on_runway)
    return pd.DataFrame(rows)


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "benchmark"
    pixel = config.PIXEL_SIZE_M[area]
    dem_raw, profile = load_dem(config.DATA_RAW / f"{area}_dem.tif")
    dem, missing = fill_missing(dem_raw)
    print(f"Loaded {area} DEM: {dem.shape[1]} x {dem.shape[0]} pixels at {pixel} m, "
          f"{100 * missing.mean():.2f}% missing (filled)")

    # Big shape -> slope.  Small bumps -> roughness.
    dem_smooth = tt.smooth_dem(dem, sigma_px=config.SMOOTH_SIGMA_M / pixel)
    dz_east, dz_north = tt.gradients(dem_smooth, pixel)
    slope = tt.slope_degrees(dz_east, dz_north)
    window = int(round(config.ROUGHNESS_WINDOW_M / pixel))
    if window % 2 == 0:          # use an odd window so it has a center pixel
        window += 1
    rough = tt.roughness(dem, dem_smooth, window_px=window)

    # Put the "missing" marker back so we never treat filled pixels as real ground.
    for layer in (slope, rough, dz_east, dz_north):
        layer[missing] = np.nan

    # Save all four layers in one file.
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out_path = config.DATA_PROCESSED / f"{area}_terrain.tif"
    out_profile = profile.copy()
    out_profile.update(count=4, dtype="float32", nodata=np.nan, compress="deflate")
    with rasterio.open(out_path, "w", **out_profile) as dst:
        for i, layer in enumerate((slope, rough, dz_east, dz_north), start=1):
            dst.write(layer, i)
        dst.descriptions = ("slope_deg", "roughness_m", "dz_east", "dz_north")
    print(f"Saved {out_path.name}")

    # Quick summary of how much ground passes the slope limit.
    flat_enough = np.nanmean(slope <= config.MAX_SLOPE_DEG) * 100
    print(f"  Median slope {np.nanmedian(slope):.1f} deg; "
          f"{flat_enough:.1f}% of pixels are at or under {config.MAX_SLOPE_DEG} deg")
    print(f"  Median roughness {np.nanmedian(rough) * 100:.1f} cm")

    if area == "benchmark":
        table = runway_check(dem_raw, slope, rough, profile)
        config.TABLES.mkdir(parents=True, exist_ok=True)
        table.to_csv(config.TABLES / "benchmark_runway_check.csv", index=False)
        print("\nRunway check (DEM vs FAA published data):")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
