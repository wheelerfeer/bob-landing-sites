"""
00_check_coverage.py
--------------------
PURPOSE
    Before downloading gigabytes of data, ask an online catalog a simple
    question: "Which datasets actually cover my study areas, and from what years?"

HOW IT WORKS (plain language)
    1. We connect to Microsoft's Planetary Computer, which keeps a STAC catalog.
       STAC (SpatioTemporal Asset Catalog) is a standard way to describe
       geospatial files: where each file covers, when it was collected, and
       where to download it.
    2. For each study area and each dataset, we search the catalog using the
       area's outline. The catalog returns "items": one item is usually one
       image tile.
    3. We count the items and record their years and pixel size, then save a
       summary table. No imagery is downloaded in this step.

HOW TO RUN
    From the project folder:   python scripts/00_check_coverage.py

OUTPUT
    outputs/tables/data_coverage.csv, and the same table printed on screen.

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import planetary_computer       # signs download links so we're allowed to read the files
import pystac_client            # talks to the STAC catalog

# Let this script find config.py, which sits one folder up.
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config


def load_study_areas():
    """Return a dictionary of {area name: bounding box} to check."""
    areas = {"Benchmark pilot": config.BENCHMARK_BBOX}

    # If the hand-drawn South Fork outline exists, add its bounding box too.
    for path in config.AOI_FILE_CANDIDATES:
        if path.exists():
            aoi = gpd.read_file(path).to_crs("EPSG:4326")   # 4326 = plain latitude/longitude
            areas["South Fork AOI"] = tuple(aoi.total_bounds)  # (minx, miny, maxx, maxy)
            break
    else:
        print("Note: no South Fork AOI file found in data/aoi/ yet; checking Benchmark only.\n")

    return areas


def summarize_items(items):
    """Pull the year(s) and pixel size out of a list of STAC items."""
    years = set()
    pixel_sizes = set()
    for item in items:
        # Some items store a single date; lidar items often store a start and end date.
        date = item.datetime or item.common_metadata.start_datetime
        if date is not None:
            years.add(date.year)
        gsd = item.properties.get("gsd")   # gsd = ground sample distance = pixel size in meters
        if gsd is not None:
            pixel_sizes.add(gsd)
    return (
        ", ".join(str(y) for y in sorted(years)) or "unknown",
        ", ".join(str(g) for g in sorted(pixel_sizes)) or "not listed",
    )


def main():
    # Open the catalog. The "modifier" signs each link so files can be read later.
    catalog = pystac_client.Client.open(config.STAC_URL, modifier=planetary_computer.sign_inplace)

    rows = []
    for area_name, bbox in load_study_areas().items():
        for collection, purpose in config.COLLECTIONS.items():
            search = catalog.search(collections=[collection], bbox=bbox)
            items = list(search.items())
            years, pixel_size = summarize_items(items)
            rows.append({
                "area": area_name,
                "dataset": collection,
                "purpose": purpose,
                "tiles_found": len(items),
                "years": years,
                "pixel_size_m": pixel_size,
            })
            print(f"{area_name:16s} | {collection:16s} | {len(items):4d} tiles | years: {years}")

    table = pd.DataFrame(rows)
    config.TABLES.mkdir(parents=True, exist_ok=True)
    out_path = config.TABLES / "data_coverage.csv"
    table.to_csv(out_path, index=False)
    print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
