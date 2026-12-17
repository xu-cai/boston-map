# Boston tourist map

A free interactive 2D and 3D tourist map of Boston and Cambridge: https://xu-cai.github.io/boston-map/

- 3D city on real terrain, every Boston and Cambridge building at its surveyed height
- 2025 aerial photos (15 cm) or a clean street map, day to night lighting from the real sun position
- 89 sights with photos, tips and nearest T station; the 16 Freedom Trail sites
- 6 guided walking tours that fly from stop to stop
- live MBTA trains and next departures at every station
- Bluebikes docks, trails, HarborWalk, public art and memorials, restaurants and cafés
- share any place or tour with a link (`#p-12`, `#tour-freedom`); works on phones and can be added to the home screen

## Data
| What | Source |
|---|---|
| Buildings and heights | Boston Planning Department (BPDA) Building Roofprints; City of Cambridge GIS; OpenStreetMap elsewhere |
| Aerial imagery | MassGIS, spring 2025 (streamed) |
| Terrain | USGS 3DEP via AWS Terrain Tiles (streamed) |
| Base map, trails, sights | © OpenStreetMap contributors, Protomaps build |
| Stations, live trains, predictions | MBTA V3 API |
| Bike docks | Bluebikes GBFS |
| Photos | Wikipedia / Wikimedia Commons; author and licence on each card |

## Build
`scripts/` holds the pipeline (see NOTES.md): `build_buildings.py` (needs geopandas) → `tiles/buildings.pmtiles`;
`fetch_photos.py --download`; `build.py` → `docs/`. Test locally with `python3 scripts/serve.py docs 8766` (range requests).
The site in `docs/` is plain static files served by GitHub Pages.
