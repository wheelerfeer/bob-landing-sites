"""
00b_check_usgs_1m.py
--------------------
PURPOSE
    The Planetary Computer check (00_check_coverage.py) found NO 2 m lidar
    products over Benchmark or the South Fork. Before giving up on high-resolution
    elevation, ask the USGS directly: does The National Map have 1-meter
    lidar DEMs or lidar point clouds for our areas?

HOW IT WORKS (plain language)
    The USGS runs a public web service, the TNM Access API, that answers
    "which products cover this box?" We send it each study area's bounding box
    and the product name, and it sends back a list of matching tiles.
    Nothing is downloaded except that list.

HOW TO RUN
    python scripts/00b_check_usgs_1m.py

OUTPUT
    outputs/tables/usgs_1m_coverage.csv, plus a printout.

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

TNM_API = "https://tnmaccess.nationalmap.gov/api/v1/products"

# Product names exactly as The National Map lists them.
DATASETS = [
    "Digital Elevation Model (DEM) 1 meter",
    "Lidar Point Cloud (LPC)",
]


def study_areas():
    """Same study areas as script 00: Benchmark box, plus the AOI file's box."""
    import geopandas as gpd
    areas = {"Benchmark pilot": config.BENCHMARK_BBOX}
    for path in config.AOI_FILE_CANDIDATES:
        if path.exists():
            areas["South Fork AOI"] = tuple(gpd.read_file(path).to_crs("EPSG:4326").total_bounds)
            break
    return areas


def query(dataset, bbox):
    """Ask the TNM API for products of one type inside one box. Returns a list of items."""
    params = {
        "datasets": dataset,
        "bbox": ",".join(f"{v:.6f}" for v in bbox),
        "max": 500,
        "outputFormat": "JSON",
    }
    url = TNM_API + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response).get("items", [])


def main():
    rows = []
    for area, bbox in study_areas().items():
        for dataset in DATASETS:
            try:
                items = query(dataset, bbox)
            except Exception as error:          # network problem or API change
                print(f"{area} | {dataset}: request failed ({error})")
                continue
            print(f"\n{area} | {dataset}: {len(items)} tiles")
            for item in items[:5]:              # show the first few titles
                print("   ", item.get("title"), "|", item.get("publicationDate"))
            for item in items:
                rows.append({
                    "area": area,
                    "dataset": dataset,
                    "title": item.get("title"),
                    "published": item.get("publicationDate"),
                    "download_url": item.get("downloadURL"),
                })

    config.TABLES.mkdir(parents=True, exist_ok=True)
    out = config.TABLES / "usgs_1m_coverage.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
