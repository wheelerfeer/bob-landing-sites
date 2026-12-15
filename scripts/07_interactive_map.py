"""
07_interactive_map.py
---------------------
PURPOSE
    The final product: an interactive web map a pilot can actually use for
    pre-flight planning. It opens in any web browser (double-click the file).

WHAT IT SHOWS
    Two confidence tiers of landing corridors (300 ft x 15 m, slope limits applied):
      Tier 1  Both models agree: the Random Forest AND the rule-based model approve
              the surface. Highest confidence.
      Tier 2  Rule-based model only: terrain fits, but the learned model was not
              confident about the surface. Check imagery before relying on it.
    Click any area for: tier, size, usable landing directions, center coordinates,
    elevation (feet), and the Random Forest's average "safe" probability.
    Optional layers: the pilot's Safe/Unsafe training polygons.
    Tools: fullscreen, distance measuring (feet), cursor coordinates, overview map.

HOW IT WORKS (plain language)
    - Folium writes a Leaflet web map (HTML + JavaScript) from Python.
    - Tier 2 = rule-based corridors with the Tier 1 areas cut out (GeoPandas overlay).
    - Elevation is read from the lidar DEM at a point inside each area;
      the average probability is read from the Random Forest probability raster
      inside each area (rasterio.mask, a "zonal statistic").
    - Shapes are converted to latitude/longitude (EPSG:4326), which web maps use.

HOW TO RUN
    python scripts/07_interactive_map.py              (South Fork, the default)

OUTPUT
    outputs/southfork_landing_map.html

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import rasterio
from folium import plugins
from rasterio.mask import mask

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

M_TO_FT = 3.28084
HA_TO_ACRES = 2.47105
MIN_TIER2_HA = 0.1          # drop slivers left over after cutting out Tier 1

STYLE = {
    "tier1": {"fill": "#1a9850", "line": "#ffffff", "name": "Tier 1: both models agree"},
    "tier2": {"fill": "#f39c12", "line": "#fff3cd", "name": "Tier 2: rule-based only (verify)"},
    "safe": {"line": "#4ea8de", "name": "Training: pilot-labeled Safe"},
    "unsafe": {"line": "#e63946", "name": "Training: pilot-labeled Unsafe"},
}


def heading_text(headings_field):
    """'000/180, 010/190, ...' -> readable ranges like '120-160 / 300-340 deg true'."""
    if not isinstance(headings_field, str) or not headings_field.strip():
        return "none"
    starts = sorted(int(h.split("/")[0]) for h in headings_field.split(","))
    all_headings = list(range(0, 180, config.HEADING_STEP_DEG))
    if starts == all_headings:
        return "All directions"
    # Group consecutive headings (10 deg apart) into runs; 170 and 0 are neighbors too.
    runs, run = [], [starts[0]]
    for h in starts[1:]:
        if h - run[-1] == config.HEADING_STEP_DEG:
            run.append(h)
        else:
            runs.append(run)
            run = [h]
    runs.append(run)
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == 180 - config.HEADING_STEP_DEG:
        runs[0] = runs.pop() + runs[0]
    parts = []
    for r in runs:
        a, b = r[0], r[-1]
        if a == b:
            parts.append(f"{a:03d}/{a + 180:03d}")
        else:
            parts.append(f"{a:03d}-{b:03d} / {(a + 180) % 360:03d}-{(b + 180) % 360:03d}")
    return "; ".join(parts) + " (deg true)"


def describe(polys, tier, dem, prob):
    """Add the popup fields: size, directions, coordinates, elevation, RF probability."""
    polys = polys.copy()
    points = polys.geometry.representative_point()          # a point guaranteed inside each shape
    elev_m = [v[0] for v in dem.sample([(p.x, p.y) for p in points])]
    probs = []
    for geom in polys.geometry:
        values, _ = mask(prob, [geom], crop=True, filled=False)
        probs.append(float(values.mean()) if values.count() else np.nan)
    lonlat = gpd.GeoSeries(points, crs=polys.crs).to_crs("EPSG:4326")

    polys["Tier"] = tier
    polys["Area"] = [f"{a:.1f} ha ({a * HA_TO_ACRES:.1f} acres)" for a in polys.area / 1e4]
    polys["Usable directions"] = polys["headings"].apply(heading_text)
    polys["Center (lat, lon)"] = [f"{p.y:.5f}, {p.x:.5f}" for p in lonlat]
    polys["Elevation"] = [f"{e * M_TO_FT:,.0f} ft" for e in elev_m]
    polys["Avg. RF safe probability"] = [f"{p:.2f}" if np.isfinite(p) else "n/a" for p in probs]
    return polys


def add_areas(m, gdf, key, fill_opacity, show=True):
    s = STYLE[key]
    fields = ["Tier", "Area", "Usable directions", "Center (lat, lon)", "Elevation", "Avg. RF safe probability"]
    folium.GeoJson(
        gdf[fields + ["geometry"]],
        name=s["name"],
        show=show,
        style_function=lambda _f, s=s, o=fill_opacity: {"color": s["line"], "weight": 1,
                                                        "fillColor": s["fill"], "fillOpacity": o},
        highlight_function=lambda _f: {"weight": 3, "color": "#00e5ff"},
        tooltip=folium.GeoJsonTooltip(fields=["Tier", "Area"], labels=False),
        popup=folium.GeoJsonPopup(fields=fields, aliases=[f + ":" for f in fields], max_width=360),
    ).add_to(m)


def add_training(m, gdf, key):
    s = STYLE[key]
    folium.GeoJson(
        gdf[["name", "label", "geometry"]],
        name=s["name"],
        show=False,
        style_function=lambda _f, s=s: {"color": s["line"], "weight": 2, "dashArray": "6 4",
                                        "fillOpacity": 0},
        tooltip=folium.GeoJsonTooltip(fields=["name", "label"], aliases=["Name:", "Label:"]),
    ).add_to(m)


def legend_html():
    def swatch(fill, line, dashed=False):
        if fill:
            return (f"<span style='display:inline-block;width:14px;height:14px;background:{fill};"
                    f"border:1px solid #555;margin-right:6px;vertical-align:middle'></span>")
        border = "dashed" if dashed else "solid"
        return (f"<span style='display:inline-block;width:14px;height:14px;border:2px {border} {line};"
                f"margin-right:6px;vertical-align:middle'></span>")
    rows = [
        swatch(STYLE["tier1"]["fill"], None) + "<b>Tier 1</b> &ndash; both models agree",
        swatch(STYLE["tier2"]["fill"], None) + "<b>Tier 2</b> &ndash; rule-based only, verify",
        swatch(None, STYLE["safe"]["line"], True) + "Training: Safe (off by default)",
        swatch(None, STYLE["unsafe"]["line"], True) + "Training: Unsafe (off by default)",
    ]
    return (
        "<div style='position:fixed;bottom:30px;left:12px;z-index:9999;background:rgba(255,255,255,0.95);"
        "padding:10px 14px;border-radius:8px;box-shadow:0 1px 6px rgba(0,0,0,0.3);"
        "font:13px/1.6 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:300px'>"
        "<div style='font-weight:600;font-size:14px;margin-bottom:4px'>Emergency landing corridors</div>"
        + "<br>".join(rows) +
        f"<div style='margin-top:6px;color:#444;font-size:12px'>Each area fits a straight "
        f"{config.MIN_LENGTH_FT} ft &times; {config.CORRIDOR_WIDTH_M * M_TO_FT:.0f} ft corridor: slope "
        f"&le;{config.MAX_SLOPE_DEG}&deg; along, &le;{config.MAX_CROSS_SLOPE_DEG}&deg; across, "
        f"bumps &le;7 in. Click an area for details.</div>"
        "<div style='margin-top:6px;color:#b00020;font-size:12px'><b>Planning aid only.</b> Deadfall, "
        "standing snags, and changes since the 2025 imagery may not be detected.</div></div>"
    )


def title_html():
    return ("<div style='position:fixed;top:12px;left:60px;z-index:9999;background:rgba(255,255,255,0.95);"
            "padding:8px 14px;border-radius:8px;box-shadow:0 1px 6px rgba(0,0,0,0.3);"
            "font:15px -apple-system,Segoe UI,Helvetica,Arial,sans-serif'>"
            "<b>South Fork Flathead, Bob Marshall Wilderness</b>"
            "<span style='color:#555'> &middot; forced-landing planning map &middot; GPHY 471</span></div>")


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "southfork"
    outputs = config.PROJECT_DIR / "outputs"
    rf = gpd.read_file(outputs / f"{area}_corridors_rf.gpkg")
    rules = gpd.read_file(outputs / f"{area}_corridors_rules.gpkg")

    # Tier 2 = rule-based corridors with Tier 1 cut out; tiny leftover slivers dropped.
    tier2 = gpd.overlay(rules, rf[["geometry"]], how="difference")
    tier2 = tier2.explode(index_parts=False)
    tier2 = tier2[tier2.area / 1e4 >= MIN_TIER2_HA]

    with rasterio.open(config.DATA_RAW / f"{area}_dem.tif") as dem, \
            rasterio.open(config.DATA_PROCESSED / f"{area}_rf_probability.tif") as prob:
        tier1 = describe(rf, "Tier 1: both models agree", dem, prob)
        tier2 = describe(tier2, "Tier 2: rule-based only (verify)", dem, prob)
    print(f"Tier 1: {len(tier1)} areas; Tier 2: {len(tier2)} areas")

    tier1 = tier1.set_geometry(tier1.geometry.simplify(1)).to_crs("EPSG:4326")
    tier2 = tier2.set_geometry(tier2.geometry.simplify(1)).to_crs("EPSG:4326")

    training = gpd.read_file(config.AOI_DIR / f"training_{area}.geojson").to_crs("EPSG:4326")
    lower = {c.lower(): c for c in training.columns}
    training = training.rename(columns={lower["name"]: "name", lower["label"]: "label"})
    training["label"] = training["label"].str.strip().str.title()

    minx, miny, maxx, maxy = training.total_bounds
    m = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=12,
                   tiles=None, control_scale=True)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Imagery &copy; Esri, Maxar, Earthstar Geographics", name="Satellite imagery").add_to(m)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        attr="&copy; Esri, USGS, NOAA", name="Topographic map").add_to(m)

    add_areas(m, tier2, "tier2", fill_opacity=0.35)
    add_areas(m, tier1, "tier1", fill_opacity=0.65)
    add_training(m, training[training.label == "Safe"], "safe")
    add_training(m, training[training.label == "Unsafe"], "unsafe")

    plugins.Fullscreen(position="topright").add_to(m)
    plugins.MeasureControl(position="topright", primary_length_unit="feet",
                           secondary_length_unit="miles", primary_area_unit="acres").add_to(m)
    plugins.MousePosition(position="bottomright", separator=" , ", num_digits=5,
                          prefix="Lat, Lon:", lat_formatter=None).add_to(m)
    plugins.MiniMap(toggle_display=True, position="bottomright").add_to(m)
    folium.LayerControl(collapsed=False, position="topright").add_to(m)
    m.get_root().html.add_child(folium.Element(legend_html()))
    m.get_root().html.add_child(folium.Element(title_html()))

    out = outputs / f"{area}_landing_map.html"
    m.save(out)
    print(f"Saved {out} (double-click to open in a browser)")


if __name__ == "__main__":
    main()
