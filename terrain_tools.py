"""
terrain_tools.py
----------------
Reusable terrain calculations. Scripts import these functions, so the math
lives in one place and can be tested on its own.

The key idea: split the ground into two parts.
  - The BIG SHAPE of the land (is it a hillside?)  -> measured by SLOPE
  - SMALL BUMPS on top of it (rocks, logs, ditches) -> measured by ROUGHNESS
We get the big shape by smoothing (blurring) the DEM. Whatever the smoothing
removed is the small bumps.

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import numpy as np
from scipy import ndimage


def smooth_dem(dem, sigma_px):
    """Blur the DEM with a Gaussian filter to keep only the big shape of the land.

    sigma_px is the blur size in pixels. A Gaussian filter replaces each pixel
    with a weighted average of its neighbors, with nearby pixels counting most.
    """
    return ndimage.gaussian_filter(dem.astype("float32"), sigma=sigma_px)


def gradients(dem_smooth, pixel_size_m):
    """Rise per meter in the east and north directions.

    np.gradient compares each pixel to its neighbors. Raster rows count DOWN
    (row 0 is the north edge), so the row-direction gradient is flipped to get
    "uphill toward the north" as a positive number.
    """
    d_row, d_col = np.gradient(dem_smooth, pixel_size_m)
    dz_east = d_col.astype("float32")
    dz_north = (-d_row).astype("float32")
    return dz_east, dz_north


def slope_degrees(dz_east, dz_north):
    """Steepest slope at each pixel, in degrees.

    The steepest rise per meter is the length of the gradient vector
    (Pythagoras: sqrt(east^2 + north^2)); arctan turns rise/run into an angle.
    """
    return np.degrees(np.arctan(np.hypot(dz_east, dz_north))).astype("float32")


def directional_slope(dz_east, dz_north, heading_deg):
    """Slope (degrees) along a compass heading. Positive = uphill in that direction.

    A heading is split into its east and north parts (sin and cos of the angle),
    and the rise along it is the matching mix of the east and north rises.
    """
    h = np.radians(heading_deg)
    rise = dz_east * np.sin(h) + dz_north * np.cos(h)
    return np.degrees(np.arctan(rise)).astype("float32")


def local_std(values, window_px):
    """Standard deviation of values in a moving square window.

    Uses the shortcut std = sqrt(mean(x^2) - mean(x)^2), where uniform_filter
    (SciPy) computes moving-window means quickly.
    """
    values = values.astype("float32")
    mean = ndimage.uniform_filter(values, size=window_px)
    mean_sq = ndimage.uniform_filter(values ** 2, size=window_px)
    variance = np.clip(mean_sq - mean ** 2, 0, None)   # clip tiny negatives from rounding
    return np.sqrt(variance).astype("float32")


def roughness(dem, dem_smooth, window_px):
    """Small-scale bumpiness in meters.

    1. residual = real ground minus smoothed ground (the small bumps only)
    2. roughness = standard deviation of the residual in a moving window
       (how much the bumps vary around each pixel)
    """
    residual = dem.astype("float32") - dem_smooth
    return local_std(residual, window_px)


def oriented_corridors(ok, heading_deg, length_px, width_px):
    """Find every place a straight corridor fits entirely inside 'ok' ground.

    ok         : True/False grid, True = ground acceptable for this heading
    heading_deg: compass direction of the corridor (0 = north, 90 = east)
    Returns a True/False grid: True for pixels that are part of at least one
    full-size corridor (length_px long, width_px wide) pointing that way.

    How (plain language):
      1. Rotate the map so the heading points left-to-right.
      2. Slide a window along each row: a spot passes only if ALL pixels in a
         window as long as the corridor are acceptable (window average = 1).
      3. Do the same across the rows for the corridor's width.
         Surviving pixels are the CENTERS of corridors that fit.
      4. Grow each center back out to the full corridor rectangle, so the
         result shows the whole usable strip, not just its middle.
      5. Rotate back and crop to the original map size.
    Morphologists call steps 2-4 an "opening" with a rectangle.
    """
    height, width = ok.shape
    angle = heading_deg - 90           # rotation that puts the heading along the rows
    rotated = ndimage.rotate(ok.astype("float32"), angle, reshape=True, order=0, cval=0.0)

    fits_length = ndimage.uniform_filter1d(rotated, length_px, axis=1, mode="constant") > 0.999
    centers = ndimage.uniform_filter1d(fits_length.astype("float32"), width_px, axis=0, mode="constant") > 0.999

    grown = ndimage.uniform_filter1d(centers.astype("float32"), width_px, axis=0, mode="constant") > 1e-3
    grown = ndimage.uniform_filter1d(grown.astype("float32"), length_px, axis=1, mode="constant") > 1e-3

    back = ndimage.rotate(grown.astype("float32"), -angle, reshape=True, order=0, cval=0.0) > 0.5
    r0 = (back.shape[0] - height) // 2
    c0 = (back.shape[1] - width) // 2
    return back[r0:r0 + height, c0:c0 + width] & ok
