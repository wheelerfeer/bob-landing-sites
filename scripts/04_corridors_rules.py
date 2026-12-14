"""
04_corridors_rules.py
---------------------
PURPOSE
    The RULE-BASED landing model. Find every place a straight landing corridor
    (300 ft long, CORRIDOR_WIDTH_M wide) fits on ground that meets the pilot's
    rules, in any of 18 compass directions. Later, the Random Forest is
    compared against this simple, transparent model.

THE RULES (all set in config.py)
    For a corridor pointing in a given direction, every pixel inside it must have:
      - slope ALONG the corridor   <= 15 degrees   (uphill or downhill)
      - slope ACROSS the corridor  <= 7 degrees    (side slope can roll the aircraft)
      - roughness                  <= MAX_ROUGHNESS_CM
      - no water nearby
      - tree cover nearby          <= MAX_TREE_FRACTION
        (share of pixels within TREE_WINDOW_M that k-means called trees;
         this turns the speckled cluster map into a smooth "how treed is it here")

HOW IT WORKS (plain language)
    1. Build the per-pixel layers above from scripts 02 and 03.
    2. For each heading (0, 10, 20 ... 170 degrees; 180-350 are the same lines
       flown the other way), mark pixels that pass the slope rules FOR THAT
       HEADING, plus the surface rules.
    3. Use terrain_tools.oriented_corridors to keep only places where a full
       corridor fits (tested on strips with known directions).
    4. Count, for each pixel, how many headings work. More headings = more
       options for wind and approach.
    5. Turn connected corridor areas into polygons (GeoPandas) with their size
       and the directions that work, and save them.
    For Benchmark, check that the runway is found and that its direction
    (140/320 degrees) is among the working headings.

HOW TO RUN
    python scripts/04_corridors_rules.py              (Benchmark)
    python scripts/04_corridors_rules.py southfork

OUTPUT
    data/processed/<area>_corridors_rules.tif   number of working headings per pixel (0 = none)
    outputs/<area>_corridors_rules.gpkg         corridor polygons (open in ArcGIS/QGIS)

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from scipy import ndimage
from shapely.geometry import shape

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
import terrain_tools as tt


def odd(n):
    """Round to a whole, odd number of pixels (windows need a center pixel)."""
    n = max(1, int(round(n)))
    return n if n % 2 == 1 else n + 1


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "benchmark"
    pixel = config.PIXEL_SIZE_M[area]
    groups = config.CLUSTER_GROUPS[area]

    with rasterio.open(config.DATA_PROCESSED / f"{area}_terrain.tif") as src:
        rough_cm = src.read(2) * 100
        dz_east, dz_north = src.read(3), src.read(4)
        profile = src.profile
    with rasterio.open(config.DATA_PROCESSED / f"{area}_clusters.tif") as src:
        clusters = src.read(1)

    valid = ~np.isnan(dz_east) & (clusters != 255)

    # Tree cover: share of tree pixels in a small moving window (0 to 1).
    trees = np.isin(clusters, groups["sparse_trees"] + groups["dense_timber"]).astype("float32")
    tree_fraction = ndimage.uniform_filter(trees, size=odd(config.TREE_WINDOW_M / pixel))

    # Water: no corridor may touch a water pixel (a lake is flat and smooth, but not landable).
    water = np.isin(clusters, groups.get("water", [])).astype("float32")
    near_water = ndimage.uniform_filter(water, size=odd(config.TREE_WINDOW_M / pixel)) > 1e-6

    surface_ok = (valid & (rough_cm <= config.MAX_ROUGHNESS_CM)
                  & (tree_fraction <= config.MAX_TREE_FRACTION) & ~near_water)
    print(f"{100 * surface_ok.mean():.1f}% of pixels pass the surface rules (roughness and trees)")

    length_px = int(round(config.MIN_LENGTH_M / pixel))
    width_px = odd(config.CORRIDOR_WIDTH_M / pixel)
    headings = list(range(0, 180, config.HEADING_STEP_DEG))
    n_headings = np.zeros(valid.shape, dtype="uint8")
    # Which headings work at each pixel, stored compactly: heading number i sets bit i
    # of a 32-bit integer (like 18 on/off switches packed into one number per pixel).
    heading_bits = np.zeros(valid.shape, dtype="uint32")

    print(f"Testing {len(headings)} headings for a {config.MIN_LENGTH_FT} ft x "
          f"{config.CORRIDOR_WIDTH_M:.0f} m corridor ({length_px} x {width_px} pixels)...")
    for i, heading in enumerate(headings):
        start = time.time()
        along = np.abs(tt.directional_slope(dz_east, dz_north, heading))
        across = np.abs(tt.directional_slope(dz_east, dz_north, heading + 90))
        ok = surface_ok & (along <= config.MAX_SLOPE_DEG) & (across <= config.MAX_CROSS_SLOPE_DEG)
        corridors = tt.oriented_corridors(ok, heading, length_px, width_px)
        n_headings += corridors
        heading_bits |= corridors.astype("uint32") << i
        print(f"  {heading:3d}/{heading + 180:3d} deg: {corridors.sum() * pixel ** 2 / 1e4:8.2f} ha "
              f"({time.time() - start:.0f} s)")

    # Save the raster: how many headings work at each pixel.
    out_profile = profile.copy()
    out_profile.update(count=1, dtype="uint8", nodata=0, compress="deflate")
    with rasterio.open(config.DATA_PROCESSED / f"{area}_corridors_rules.tif", "w", **out_profile) as dst:
        dst.write(n_headings, 1)

    # Polygons: connected areas where at least one heading works.
    any_corridor = n_headings > 0
    labels, n_areas = ndimage.label(any_corridor)   # connected-component labeling (SciPy)
    boxes = ndimage.find_objects(labels)            # bounding box of each area, for speed
    records = []
    for geom, value in shapes(labels.astype("int32"), mask=any_corridor, transform=profile["transform"]):
        box = boxes[int(value) - 1]
        region = labels[box] == int(value)
        bits = int(np.bitwise_or.reduce(heading_bits[box][region]))
        directions = [h for i, h in enumerate(headings) if bits >> i & 1]
        records.append({
            "geometry": shape(geom),
            "area_ha": round(region.sum() * pixel ** 2 / 1e4, 2),
            "n_headings": len(directions),
            "headings": ", ".join(f"{h:03d}/{h + 180:03d}" for h in directions),
        })
    polygons = gpd.GeoDataFrame(records, crs=profile["crs"])
    out_gpkg = config.PROJECT_DIR / "outputs" / f"{area}_corridors_rules.gpkg"
    polygons.to_file(out_gpkg, driver="GPKG")
    print(f"\n{n_areas} separate landing areas found; total "
          f"{any_corridor.sum() * pixel ** 2 / 1e4:.1f} ha. Saved raster and {out_gpkg.name}")

    if area == "benchmark":
        runway = np.load(config.DATA_PROCESSED / "benchmark_runway_mask.npy")
        covered = 100 * any_corridor[runway].mean()
        near_140 = [h for h in headings if abs(h - 140) <= config.HEADING_STEP_DEG]
        runway_dirs = [h for i, h in enumerate(headings)
                       if h in near_140 and (heading_bits[runway] >> i & 1).mean() > 0.5]
        print(f"\nRunway check: {covered:.0f}% of runway pixels fall inside a corridor.")
        print(f"Headings within {config.HEADING_STEP_DEG} deg of the runway's 140 deg that cover most "
              f"of it: {runway_dirs if runway_dirs else 'none'}")


if __name__ == "__main__":
    main()
