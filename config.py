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
MODELS = PROJECT_DIR / "models"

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

# Pixel size (meters) that every layer is aligned to, per study area.
# Benchmark is small, so we keep the full 1 m detail. The South Fork area is
# about 30 x 22 km: at 1 m that is ~660 million pixels per layer (too much for
# a laptop), so we use 2 m there. A 300 ft corridor is still ~46 pixels long.
PIXEL_SIZE_M = {"benchmark": 1.0, "southfork": 2.0}

# ---------------------------------------------------------------------------
# Terrain settings (used by terrain_tools.py and script 02)
# ---------------------------------------------------------------------------
SMOOTH_SIGMA_M = 3.0        # blur size for the "big shape" of the land, in meters
ROUGHNESS_WINDOW_M = 5.0    # window for measuring small bumps, in meters
RUNWAY_HALF_WIDTH_M = 15.0  # Benchmark runway is 100 ft (~30 m) wide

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

# ---------------------------------------------------------------------------
# Machine-learning settings
# ---------------------------------------------------------------------------
RANDOM_SEED = 42            # fixed so results are the same every run (reproducible)

# Unsupervised land cover (script 03)
TEXTURE_WINDOW_M = 5.0      # window for photo texture (tree crowns vs. smooth meadow)
KMEANS_SAMPLE = 200_000     # pixels used to fit k-means
N_CLUSTERS = 6              # chosen k; revisit after looking at the elbow chart

# Names given to each cluster after comparing the cluster map with the photo
# (field check by the pilot, Dec 12). Clusters 0, 2, 3 and 5 are all dense
# conifer timber that k-means split by brightness (sun, shade, shadow).
CLUSTER_NAMES = {
    "benchmark": {
        0: "dense timber (sunlit)",
        1: "open ground (runway, road, meadow, gravel)",
        2: "dense timber (shadow)",
        3: "dense timber (shaded)",
        4: "sparse trees",
        5: "dense timber (textured)",
    },
}

# The same clusters grouped by what they mean for a landing.
CLUSTER_GROUPS = {
    "benchmark": {
        "open_ground": [1],
        "sparse_trees": [4],
        "dense_timber": [0, 2, 3, 5],
    },
}

# ---------------------------------------------------------------------------
# Corridor rules (script 04). Defaults chosen tonight; the pilot can adjust.
# ---------------------------------------------------------------------------
CORRIDOR_WIDTH_M = 15.0     # ~50 ft: wingspan of a typical single (~36 ft) plus margin
HEADING_STEP_DEG = 10       # test headings 0, 10, ... 170 (each also covers its reciprocal)
MAX_ROUGHNESS_CM = 7 * 2.54  # 7 inches (pilot's limit); bumps rougher than this disqualify a corridor
TREE_WINDOW_M = 9.0         # neighborhood used to measure tree cover
MAX_TREE_FRACTION = 0.2     # at most 20% of that neighborhood may be tree pixels
