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

## Transport model
An activity-based transport model of MAPC's 22-town Inner Core, with an optimiser: https://xu-cai.github.io/boston-map/transport/

- 1.75 million synthetic residents (Census ACS/PUMS) with full weekday activity schedules (NHTS), plus 230,000 in-commuters (LODES)
- Destination and mode choice; transit routed through the real MBTA timetable (GTFS, RAPTOR); hourly road assignment with congestion
- Calibrated to MBTA boardings by line and the rush-hour congestion index
- 11 policy options (bus lanes, bus/subway frequency, regional rail, Red-Blue Connector, Urban Ring, fares, congestion charge, parking, bike lanes, homes near stations) with MBTA/NTD costs
- Valuation: time savings (logsums), access-led GDP (UK DfT TAG A2.4), CO₂ at $190/t, net public cost
- NSGA-II search over all 93,312 combinations with a surrogate fitted to full model runs; the best packages were re-checked with full runs

Code in `model/` (Python, numba, pymoo). Input data and run outputs (`work/`, `raw/`) are not in the repository.

### Reproducing the model
- `requirements-model.txt` lists the Python packages.
- `scripts/get_model_data.sh` downloads the input data (Census ACS/PUMS, LODES, NHTS 2017/2022, MBTA GTFS and ridership, OSM roads) and the built synthetic population, networks and reference run from the `model-data-2026-12-18` release.
- `work/` holds the run definitions (`singles.json`, `combos.json`, queues), the run scripts, the calibration (`calib.npz`), every scenario's results (`work/scen/*.json`) and the optimiser output (`work/opt/`).
- Run one scenario: `python model/run_scenario.py my_run '{"cordon": 2, "fares": 3}'`. Run a list: `python model/batch.py work/singles.json`. Then: `python model/optimise.py fit`, `search`, `check`, and `python model/export_web.py summary`.
