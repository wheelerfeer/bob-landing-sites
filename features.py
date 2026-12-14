"""
features.py
-----------
Builds the per-pixel "features" (the numbers the Random Forest looks at)
from the outputs of scripts 01-03. Used by both training (script 05) and
mapping (script 06), so both use exactly the same definitions.

FEATURES (one value per pixel)
    slope_deg         steepest slope of the smoothed ground
    roughness_cm      small bumps at this pixel
    roughness_max_cm  worst bump within a corridor-width window ("is there a
                      log or boulder nearby?"); a maximum filter (SciPy)
    ndvi              vegetation index from the photo
    brightness        average of red, green, blue
    nir               near-infrared brightness
    texture           variation of near-infrared in a small window
    tree_fraction     share of k-means "tree" pixels nearby (0-1)
    water_fraction    share of k-means "water" pixels nearby (0-1)

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import numpy as np
import rasterio
from scipy import ndimage

import config
import terrain_tools as tt

FEATURE_NAMES = ["slope_deg", "roughness_cm", "roughness_max_cm", "ndvi", "brightness",
                 "nir", "texture", "tree_fraction", "water_fraction"]


def odd(n):
    """Round to a whole, odd number of pixels (windows need a center pixel)."""
    n = max(1, int(round(n)))
    return n if n % 2 == 1 else n + 1


def build_features(area):
    """Return (features dict of 2-D float32 arrays, valid mask, raster profile)."""
    pixel = config.PIXEL_SIZE_M[area]
    groups = config.CLUSTER_GROUPS[area]
    out = {}

    with rasterio.open(config.DATA_PROCESSED / f"{area}_terrain.tif") as src:
        out["slope_deg"] = src.read(1)
        out["roughness_cm"] = src.read(2) * 100
        profile = src.profile
    rough_filled = np.nan_to_num(out["roughness_cm"], nan=0.0)
    out["roughness_max_cm"] = ndimage.maximum_filter(
        rough_filled, size=odd(config.CORRIDOR_WIDTH_M / pixel)).astype("float32")

    with rasterio.open(config.DATA_RAW / f"{area}_naip.tif") as src:
        red, green, blue, nir = (src.read(b).astype("float32") for b in (1, 2, 3, 4))
    has_photo = red > 0
    out["ndvi"] = (nir - red) / np.maximum(nir + red, 1)
    out["brightness"] = (red + green + blue) / 3
    out["nir"] = nir
    out["texture"] = tt.local_std(nir, odd(config.TEXTURE_WINDOW_M / pixel))
    del red, green, blue

    with rasterio.open(config.DATA_PROCESSED / f"{area}_clusters.tif") as src:
        clusters = src.read(1)
    window = odd(config.TREE_WINDOW_M / pixel)
    trees = np.isin(clusters, groups["sparse_trees"] + groups["dense_timber"]).astype("float32")
    water = np.isin(clusters, groups.get("water", [])).astype("float32")
    out["tree_fraction"] = ndimage.uniform_filter(trees, size=window)
    out["water_fraction"] = ndimage.uniform_filter(water, size=window)
    del trees, water

    valid = has_photo & ~np.isnan(out["slope_deg"]) & (clusters != 255)
    return out, valid, profile


def rule_surface(feat):
    """The rule-based model's per-pixel test, written with the same features.

    (Direction-specific slope limits are applied later by the corridor finder;
    here a pixel's steepest slope must be within the along-track limit.)
    """
    return ((feat["slope_deg"] <= config.MAX_SLOPE_DEG)
            & (feat["roughness_cm"] <= config.MAX_ROUGHNESS_CM)
            & (feat["tree_fraction"] <= config.MAX_TREE_FRACTION)
            & (feat["water_fraction"] < 1e-6))   # tiny tolerance for rounding in the moving average
