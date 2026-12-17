# Boston tourist map (17 Dec 2026)
Artifact (private): https://claude.ai/artifact/AXrxmws3FJyF1WGdnP7rrT (slug 4d3159da-a529-467f-ad34-2dc8bb595c08)

## Pipeline
1. Basemap: `pmtiles extract https://build.protomaps.com/20261216.pmtiles tiles/boston.pmtiles --bbox=-71.20,42.285,-70.95,42.415 --maxzoom=15` (19 MB, Protomaps v4 schema, OSM building heights).
2. raw/: Overpass (maps.mail.ru mirror; run queries one at a time, parallel = 504): transit.json (MBTA route relations, out geom), trails.json (route=hiking|foot|bicycle), stations.json, tourism.json (tourism/historic), names.json (curated names, for snapping). bluebikes.json = GBFS station_information (Overpass failed for bike rental).
3. scripts/places.py = curated ~89 places, 14 neighbourhoods, 6 tours (hand-written text). scripts/build.py → page/data/layers.json, archive split into 512 KiB base64 chunks page/data/b/NNN.txt + archive.json, fonts.json (Noto Sans glyphs copied from zurich_map_dataset/raw/fonts).
4. Page: page/index.html, MapLibre 5.24.1 + pmtiles 4.5.0 + @protomaps/basemaps 5.7.2 (unpkg). ChunkSource fetches only chunks a view needs. Style rebuilt (setStyle diff) when sun slider crosses night.
5. Test: serve page/ with `python3 -m http.server 8765`, `PORT=9334 python3 scripts/cdp.py URL out.png "<js>" wait w h`.
6. Publish with publish_files (41 files, ~27 MB).
