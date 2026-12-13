"""
01_get_data.py
--------------
PURPOSE
    Download the two inputs for one study area and line them up pixel-for-pixel:
      1. USGS 1-meter lidar elevation model (bare ground)
      2. NAIP aerial photo (red, green, blue, near-infrared), resampled to match

HOW IT WORKS (plain language)
    Elevation
      - Script 00b saved a table of USGS 1 m DEM tiles and their download links.
      - Each tile is 10 km x 10 km, much bigger than we need. Instead of
        downloading whole tiles, Rasterio reads ONLY the part inside our study
        box, straight from the internet ("/vsicurl/" tells it to read a web file).
      - The pieces are stitched into one raster (a "mosaic") and saved.
    Aerial photo
      - We search the Planetary Computer STAC catalog for NAIP photos over the
        box and keep the most recent year.
      - NAIP pixels are about 0.3 m; we average them down to 1 m and "reproject"
        them onto the exact same grid as the elevation model, so pixel [i, j]
        in one layer is the same spot on the ground as pixel [i, j] in the other.

HOW TO RUN
    python scripts/01_get_data.py              (Benchmark pilot, the default)
    python scripts/01_get_data.py southfork    (main study area; larger, run later)

OUTPUT
    data/raw/<area>_dem.tif     elevation in meters
    data/raw/<area>_naip.tif    4-band photo, aligned to the DEM

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
from affine import Affine                       # small library that comes with Rasterio
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

# Settings that make GDAL (the engine under Rasterio) read web files efficiently.
GDAL_WEB_SETTINGS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",   # don't list the whole web folder first
    "GDAL_HTTP_MAX_RETRY": "5",                    # retry if the connection hiccups
    "GDAL_HTTP_RETRY_DELAY": "2",
}

# The two study areas: a short name used in file names, and the name used in the coverage table.
AREAS = {
    "benchmark": "Benchmark pilot",
    "southfork": "South Fork AOI",
}


def get_bbox(area_key):
    """Return the area's bounding box in longitude/latitude."""
    if area_key == "benchmark":
        return config.BENCHMARK_BBOX
    for path in config.AOI_FILE_CANDIDATES:
        if path.exists():
            return tuple(gpd.read_file(path).to_crs("EPSG:4326").total_bounds)
    raise FileNotFoundError("No South Fork AOI file in data/aoi/")


def dem_urls(area_key):
    """Read script 00b's table and return the DEM download links for this area.

    Some spots are covered by two lidar projects (Phase 3, flown 2021, and
    Phase 4, flown 2022). We list the newer project first; when stitching,
    the first file wins wherever both have data, and the older one fills gaps.
    """
    table = pd.read_csv(config.TABLES / "usgs_1m_coverage.csv")
    rows = table[(table["area"] == AREAS[area_key]) & (table["dataset"].str.contains("1 meter"))].copy()
    if rows.empty:
        raise ValueError("No 1 m DEM tiles in the table. Run scripts/00b_check_usgs_1m.py first.")
    rows["phase"] = rows["title"].str.extract(r"Phase(\d)", expand=False).astype(float)
    rows = rows.sort_values("phase", ascending=False)
    return rows["download_url"].tolist()


def get_dem(area_key, bbox_lonlat, out_path, pixel_size):
    """Read just our study box from each DEM tile, stitch them, and save one file."""
    urls = dem_urls(area_key)
    print(f"Reading {len(urls)} DEM tiles (only the part inside the study box)...")

    with rasterio.Env(**GDAL_WEB_SETTINGS):
        sources = [rasterio.open("/vsicurl/" + url) for url in urls]

        # All tiles must use the same map projection, or they can't be stitched directly.
        crs_list = {str(src.crs) for src in sources}
        if len(crs_list) > 1:
            raise ValueError(f"DEM tiles use different projections: {crs_list}")
        crs = sources[0].crs

        # Convert our longitude/latitude box into the DEM's projection (meters).
        bounds = transform_bounds("EPSG:4326", crs, *bbox_lonlat)

        # merge() stitches the tiles, cropped to our box, at 1 m pixels.
        mosaic, transform = merge(sources, bounds=bounds, res=pixel_size)
        nodata = sources[0].nodata
        for src in sources:
            src.close()

    profile = {
        "driver": "GTiff", "dtype": mosaic.dtype, "count": 1,
        "height": mosaic.shape[1], "width": mosaic.shape[2],
        "crs": crs, "transform": transform, "nodata": nodata,
        "compress": "deflate", "tiled": True, "blockxsize": 512, "blockysize": 512,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mosaic)

    valid = mosaic[0][mosaic[0] != nodata]
    print(f"  Saved {out_path.name}: {mosaic.shape[2]} x {mosaic.shape[1]} pixels, "
          f"elevation {valid.min():.0f} to {valid.max():.0f} m, "
          f"{100 * (1 - valid.size / mosaic[0].size):.1f}% missing")


def get_naip(bbox_lonlat, dem_path, out_path, pixel_size):
    """Find the newest NAIP photos over the box and put them on the DEM's 1 m grid."""
    catalog = pystac_client.Client.open(config.STAC_URL, modifier=planetary_computer.sign_inplace)
    items = list(catalog.search(collections=["naip"], bbox=bbox_lonlat).items())
    newest_year = max(item.datetime.year for item in items)
    items = [item for item in items if item.datetime.year == newest_year]
    print(f"Reading {len(items)} NAIP photo tiles from {newest_year}...")

    # The DEM defines the target grid: its projection, pixel size, and extent.
    with rasterio.open(dem_path) as dem:
        dst_crs, dst_transform = dem.crs, dem.transform
        dst_shape = (dem.height, dem.width)
        dem_bounds = dem.bounds

    result = np.zeros((4, *dst_shape), dtype="uint8")   # 0 = no photo yet

    with rasterio.Env(**GDAL_WEB_SETTINGS):
        for item in items:
            with rasterio.open(item.assets["image"].href) as src:
                # 1. Find the part of this photo tile that overlaps our box.
                box = transform_bounds(dst_crs, src.crs, *dem_bounds)
                window = from_bounds(*box, transform=src.transform)
                try:
                    window = window.intersection(Window(0, 0, src.width, src.height))
                except Exception:
                    continue   # this tile doesn't overlap our box
                window = window.round_offsets().round_lengths()
                if window.width < 1 or window.height < 1:
                    continue

                # 2. Read it already averaged down to about 1 m. Asking for a smaller
                #    output lets GDAL use the file's built-in low-resolution copies,
                #    so much less data comes over the internet.
                out_w = max(1, round(window.width * src.res[0] / pixel_size))
                out_h = max(1, round(window.height * src.res[1] / pixel_size))
                data = src.read([1, 2, 3, 4], window=window, out_shape=(4, out_h, out_w),
                                resampling=Resampling.average)
                src_transform = src.window_transform(window) * Affine.scale(
                    window.width / out_w, window.height / out_h)

                # 3. Reproject each band onto the DEM grid, filling only empty pixels.
                for band in range(4):
                    layer = np.zeros(dst_shape, dtype="uint8")
                    reproject(source=data[band], destination=layer,
                              src_transform=src_transform, src_crs=src.crs,
                              dst_transform=dst_transform, dst_crs=dst_crs,
                              src_nodata=0, dst_nodata=0,
                              resampling=Resampling.bilinear)
                    empty = result[band] == 0
                    result[band][empty] = layer[empty]

    profile = {
        "driver": "GTiff", "dtype": "uint8", "count": 4,
        "height": dst_shape[0], "width": dst_shape[1],
        "crs": dst_crs, "transform": dst_transform, "nodata": 0,
        "compress": "deflate", "tiled": True, "blockxsize": 512, "blockysize": 512,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(result)
        dst.descriptions = ("red", "green", "blue", "near_infrared")
    covered = 100 * (result[0] > 0).mean()
    print(f"  Saved {out_path.name}: {covered:.1f}% of pixels have photo data")


def main():
    area_key = sys.argv[1] if len(sys.argv) > 1 else "benchmark"
    if area_key not in AREAS:
        raise SystemExit(f"Unknown area '{area_key}'. Use one of: {list(AREAS)}")

    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    bbox = get_bbox(area_key)
    pixel_size = config.PIXEL_SIZE_M[area_key]
    dem_path = config.DATA_RAW / f"{area_key}_dem.tif"
    naip_path = config.DATA_RAW / f"{area_key}_naip.tif"

    get_dem(area_key, bbox, dem_path, pixel_size)
    get_naip(bbox, dem_path, naip_path, pixel_size)
    print("\nDone.")


if __name__ == "__main__":
    main()
