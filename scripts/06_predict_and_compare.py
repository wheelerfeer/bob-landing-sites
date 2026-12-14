"""
06_predict_and_compare.py
-------------------------
PURPOSE
    Use the trained Random Forest to map safe ground over the whole study
    area, find 300 ft corridors on it, and compare the result with the
    rule-based model's corridors (script 04).

HOW IT WORKS (plain language)
    1. Build the same 9 features for every pixel (features.py).
    2. Ask the forest for a "safe" probability, but only for pixels where a
       corridor is physically possible (steepest slope <= 15 deg). Steeper
       pixels can never be in a corridor, so skipping them saves a lot of time.
       Pixels are processed half a million at a time to limit memory use.
    3. Pixels with probability >= RF_SAFE_THRESHOLD count as safe surface.
    4. The SAME corridor finder as script 04 runs on that surface, with the same
       direction-specific slope limits (15 deg along, 7 deg across). So the
       only difference between the two models is how the SURFACE is judged:
       fixed thresholds vs. learned from the pilot's examples.
    5. Compare the two corridor maps: total area, number of separate landing
       areas, and how much they agree.

HOW TO RUN
    python scripts/06_predict_and_compare.py              (South Fork, the default)
    (run script 04 for the same area first)

OUTPUT
    data/processed/<area>_rf_probability.tif      safe probability (0-1) per pixel
    data/processed/<area>_corridors_rf.tif        number of working headings (RF surface)
    outputs/<area>_corridors_rf.gpkg              RF corridor polygons
    outputs/tables/<area>_model_comparison.csv

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
import time
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from scipy import ndimage
from shapely.geometry import shape

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
import features as ft
import terrain_tools as tt

CHUNK = 500_000


def corridor_polygons(n_headings, heading_bits, headings, pixel, profile):
    """Connected corridor areas -> polygons with size and working directions."""
    any_corridor = n_headings > 0
    labels, n_areas = ndimage.label(any_corridor)
    boxes = ndimage.find_objects(labels)
    records = []
    for geom, value in shapes(labels.astype("int32"), mask=any_corridor, transform=profile["transform"]):
        box = boxes[int(value) - 1]
        region = labels[box] == int(value)
        bits = int(np.bitwise_or.reduce(heading_bits[box][region]))
        directions = [h for i, h in enumerate(headings) if bits >> i & 1]
        records.append({"geometry": shape(geom),
                        "area_ha": round(region.sum() * pixel ** 2 / 1e4, 2),
                        "n_headings": len(directions),
                        "headings": ", ".join(f"{h:03d}/{h + 180:03d}" for h in directions)})
    return gpd.GeoDataFrame(records, crs=profile["crs"]), n_areas


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "southfork"
    pixel = config.PIXEL_SIZE_M[area]
    model = joblib.load(config.MODELS / f"{area}_rf.joblib")["model"]

    print("Building features...")
    feat, valid, profile = ft.build_features(area)

    # 1-3. Probability of "safe" where a corridor is physically possible.
    candidates = np.flatnonzero((valid & (feat["slope_deg"] <= config.MAX_SLOPE_DEG)).ravel())
    print(f"Predicting {candidates.size:,} pixels with slope <= {config.MAX_SLOPE_DEG} deg...")
    prob = np.zeros(valid.size, dtype="float32")
    columns = [feat[name].ravel() for name in ft.FEATURE_NAMES]
    start = time.time()
    for i in range(0, candidates.size, CHUNK):
        idx = candidates[i:i + CHUNK]
        X = np.column_stack([col[idx] for col in columns])
        prob[idx] = model.predict_proba(X)[:, 1]
        if (i // CHUNK) % 20 == 0:
            print(f"  {100 * (i + idx.size) / candidates.size:5.1f}%  ({time.time() - start:.0f} s)")
    prob = prob.reshape(valid.shape)
    del columns, feat

    out_profile = profile.copy()
    out_profile.update(count=1, dtype="float32", nodata=None, compress="deflate")
    with rasterio.open(config.DATA_PROCESSED / f"{area}_rf_probability.tif", "w", **out_profile) as dst:
        dst.write(prob, 1)
    rf_surface = valid & (prob >= config.RF_SAFE_THRESHOLD)
    del prob
    print(f"{100 * rf_surface.mean():.1f}% of pixels have a safe probability >= {config.RF_SAFE_THRESHOLD}")

    # 4. Same corridor finder as script 04.
    with rasterio.open(config.DATA_PROCESSED / f"{area}_terrain.tif") as src:
        dz_east, dz_north = src.read(3), src.read(4)
    length_px = int(round(config.MIN_LENGTH_M / pixel))
    width_px = ft.odd(config.CORRIDOR_WIDTH_M / pixel)
    headings = list(range(0, 180, config.HEADING_STEP_DEG))
    n_headings = np.zeros(rf_surface.shape, dtype="uint8")
    heading_bits = np.zeros(rf_surface.shape, dtype="uint32")
    print(f"Testing {len(headings)} headings on the Random Forest surface...")
    for i, heading in enumerate(headings):
        start = time.time()
        along = np.abs(tt.directional_slope(dz_east, dz_north, heading))
        across = np.abs(tt.directional_slope(dz_east, dz_north, heading + 90))
        ok = rf_surface & (along <= config.MAX_SLOPE_DEG) & (across <= config.MAX_CROSS_SLOPE_DEG)
        del along, across
        corridors = tt.oriented_corridors(ok, heading, length_px, width_px)
        n_headings += corridors
        heading_bits |= corridors.astype("uint32") << i
        print(f"  {heading:3d}/{heading + 180:3d} deg: {corridors.sum() * pixel ** 2 / 1e4:8.2f} ha "
              f"({time.time() - start:.0f} s)")

    out_profile.update(dtype="uint8", nodata=0)
    with rasterio.open(config.DATA_PROCESSED / f"{area}_corridors_rf.tif", "w", **out_profile) as dst:
        dst.write(n_headings, 1)
    polygons, n_areas_rf = corridor_polygons(n_headings, heading_bits, headings, pixel, profile)
    polygons.to_file(config.PROJECT_DIR / "outputs" / f"{area}_corridors_rf.gpkg", driver="GPKG")

    # 5. Compare with the rule-based corridors from script 04.
    with rasterio.open(config.DATA_PROCESSED / f"{area}_corridors_rules.tif") as src:
        rules = src.read(1) > 0
    rf = n_headings > 0
    both = (rules & rf).sum()
    either = (rules | rf).sum()
    ha = pixel ** 2 / 1e4
    _, n_areas_rules = ndimage.label(rules)
    comparison = pd.DataFrame([
        {"measure": "corridor area, rule-based (ha)", "value": round(rules.sum() * ha, 1)},
        {"measure": "corridor area, Random Forest (ha)", "value": round(rf.sum() * ha, 1)},
        {"measure": "separate landing areas, rule-based", "value": n_areas_rules},
        {"measure": "separate landing areas, Random Forest", "value": n_areas_rf},
        {"measure": "area found by both (ha)", "value": round(both * ha, 1)},
        {"measure": "area found only by rule-based (ha)", "value": round((rules & ~rf).sum() * ha, 1)},
        {"measure": "area found only by Random Forest (ha)", "value": round((rf & ~rules).sum() * ha, 1)},
        {"measure": "agreement (intersection over union)", "value": round(both / either, 3) if either else None},
    ])
    comparison.to_csv(config.TABLES / f"{area}_model_comparison.csv", index=False)
    print("\nMODEL COMPARISON (corridors)")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
