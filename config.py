"""
config.py
---------
One place for every setting the project uses. Every script imports from here,
so if we change a number (like the maximum slope), it changes everywhere at once.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folders (built relative to this file, so the code runs on any computer)
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_RAW = PROJECT_DIR / "data" / "raw"
DATA_PROCESSED = PROJECT_DIR / "data" / "processed"
AOI_DIR = PROJECT_DIR / "data" / "aoi"
FIGURES = PROJECT_DIR / "outputs" / "figures"
TABLES = PROJECT_DIR / "outputs" / "tables"

# ---------------------------------------------------------------------------
# Landing-site rules (set by the pilot: Wheeler Feer)
# ---------------------------------------------------------------------------
MIN_LENGTH_FT = 300                      # shortest usable landing corridor
MIN_LENGTH_M = MIN_LENGTH_FT * 0.3048    # = 91.44 m; rasters are in meters
MAX_SLOPE_DEG = 15                       # steepest acceptable slope ALONG the landing direction
MAX_CROSS_SLOPE_DEG = 7                  # steepest acceptable slope ACROSS the landing direction
                                         # (side slope can roll the aircraft, so it is stricter)
SLOPE_SENSITIVITY_DEG = [5, 10, 15]      # re-run with these along-track limits for the uncertainty analysis

# ---------------------------------------------------------------------------
# Study areas, as bounding boxes: (min longitude, min latitude, max longitude, max latitude)
# ---------------------------------------------------------------------------
# Benchmark (3U7) pilot box. The runway ends are at about
# N47.4883 W112.8802 and N47.4758 W112.8645 (FAA data via SkyVector).
# This box adds roughly 1.2-1.5 km of margin around the runway.
BENCHMARK_BBOX = (-112.900, 47.465, -112.845, 47.500)

# Runway ends (latitude, longitude) and published elevations in feet,
# from the FAA airport record (via SkyVector). Used later to check the DEM.
BENCHMARK_RUNWAY_ENDS = {
    "RWY 12": {"lat": 47.488333, "lon": -112.880167, "elev_ft": 5316.0},
    "RWY 30": {"lat": 47.475833, "lon": -112.864500, "elev_ft": 5434.0},
}

# Pixel size (meters) that every layer is aligned to.
PIXEL_SIZE_M = 1.0

# Main study area: South Fork Flathead above the White River confluence.
# Drawn by hand and saved as a GeoJSON or KML file in data/aoi/.
# Scripts read its outline from that file, so there is no box here yet.
AOI_FILE_CANDIDATES = [
    AOI_DIR / "south_fork_aoi.geojson",
    AOI_DIR / "south_fork_aoi.kml",
]

# ---------------------------------------------------------------------------
# Data sources: Microsoft Planetary Computer STAC catalog
# ---------------------------------------------------------------------------
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

# Collections we want to check, with a short note on what each is for.
COLLECTIONS = {
    "3dep-lidar-dtm": "Bare-earth elevation from lidar (ground surface)",
    "3dep-lidar-hag": "Height above ground from lidar (trees and obstacles)",
    "3dep-seamless": "USGS seamless DEM (backup if lidar is missing)",
    "naip": "Aerial photos, about 1 m or better (for land cover)",
}
