"""
07_interactive_map.py
---------------------
PURPOSE
    One interactive web map with everything a reader needs to explore the
    results: satellite imagery, the rule-based corridors, the Random Forest
    corridors, and the pilot's training polygons. It opens in any web browser,
    so the instructor can pan, zoom, and click on a landing area to see its
    size and working directions.

HOW IT WORKS (plain language)
    - Folium is a Python library that writes a Leaflet web map (HTML + JavaScript).
    - Each layer is converted to latitude/longitude (EPSG:4326, what web maps use),
      lightly simplified so the file stays small, and added with a tooltip.
    - A layer control (top right) turns layers on and off.

HOW TO RUN
    python scripts/07_interactive_map.py              (South Fork, the default)

OUTPUT
    outputs/southfork_landing_map.html   (double-click to open in a browser)

Code written with help from Claude (Anthropic, 2026); see README for citation.
"""

import sys
from pathlib import Path

import folium
import geopandas as gpd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

IMAGERY = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def to_web(gdf, simplify_m):
    """Simplify (in meters) and convert to latitude/longitude."""
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.simplify(simplify_m)
    return gdf.to_crs("EPSG:4326")


def add_layer(m, gdf, name, color, fields, aliases, show=True, fill_opacity=0.45):
    folium.GeoJson(
        gdf,
        name=name,
        show=show,
        style_function=lambda _f, c=color, o=fill_opacity: {"color": c, "weight": 1,
                                                            "fillColor": c, "fillOpacity": o},
        tooltip=folium.GeoJsonTooltip(fields=fields, aliases=aliases),
    ).add_to(m)


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "southfork"
    outputs = config.PROJECT_DIR / "outputs"
    rules = to_web(gpd.read_file(outputs / f"{area}_corridors_rules.gpkg"), 2)
    rf = to_web(gpd.read_file(outputs / f"{area}_corridors_rf.gpkg"), 2)

    training = gpd.read_file(config.AOI_DIR / f"training_{area}.geojson").to_crs("EPSG:4326")
    lower = {c.lower(): c for c in training.columns}
    training = training.rename(columns={lower["name"]: "name", lower["label"]: "label"})
    training["label"] = training["label"].str.strip().str.title()

    minx, miny, maxx, maxy = training.total_bounds            # center the map on the study area
    m = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=12,
                   tiles=None, control_scale=True)
    folium.TileLayer(IMAGERY, attr="Imagery: Esri, Maxar, Earthstar Geographics", name="Satellite").add_to(m)
    folium.TileLayer("OpenStreetMap", name="Topographic (OpenStreetMap)").add_to(m)

    corridor_fields = ["area_ha", "n_headings", "headings"]
    corridor_aliases = ["Area (ha)", "Working directions", "Headings"]
    add_layer(m, rules, f"Rule-based corridors ({len(rules)} areas)", "#ff9f1c",
              corridor_fields, corridor_aliases, show=False, fill_opacity=0.35)
    add_layer(m, rf, f"Random Forest corridors ({len(rf)} areas)", "#2ec4b6",
              corridor_fields, corridor_aliases, fill_opacity=0.6)
    add_layer(m, training[training.label == "Safe"], "Training polygons: Safe", "#3a86ff",
              ["name", "label"], ["Name", "Label"], show=False, fill_opacity=0.15)
    add_layer(m, training[training.label == "Unsafe"], "Training polygons: Unsafe", "#e63946",
              ["name", "label"], ["Name", "Label"], show=False, fill_opacity=0.15)

    folium.LayerControl(collapsed=False).add_to(m)
    title = ("<div style='position: fixed; bottom: 20px; left: 20px; z-index: 9999; background: white; "
             "padding: 8px 12px; border-radius: 6px; font: 13px sans-serif; max-width: 320px;'>"
             "<b>Emergency landing corridors, South Fork Flathead</b><br>"
             f"300 ft x {config.CORRIDOR_WIDTH_M:.0f} m corridors; slope &le; {config.MAX_SLOPE_DEG}&deg; along, "
             f"&le; {config.MAX_CROSS_SLOPE_DEG}&deg; across.<br>"
             "Planning aid only: deadfall and standing snags may not be detected.</div>")
    m.get_root().html.add_child(folium.Element(title))

    out = outputs / f"{area}_landing_map.html"
    m.save(out)
    print(f"Saved {out} (double-click to open in a browser)")


if __name__ == "__main__":
    main()
