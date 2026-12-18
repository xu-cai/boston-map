#!/bin/sh
# Restore the transport model's input data (raw/) and built population/network (work/) from the GitHub release,
# then unpack the source archives into the folders the model reads.
set -e
cd "$(dirname "$0")/.."
TAG=model-data-2026-12-18
gh release download "$TAG" -R xu-cai/boston-map -p 'boston-model-*.tar.gz' -D . --clobber
tar -xzf boston-model-inputs.tar.gz && tar -xzf boston-model-build.tar.gz
cd raw/t
unzip -oq MBTA_GTFS.zip -d gtfs
unzip -oq nhts2017.zip -d nhts17
unzip -oq nhts2022.zip -d nhts22
unzip -oq csv_hma.zip -d pums && unzip -oq csv_pma.zip -d pums
echo "Data restored. Run a scenario with: python model/run_scenario.py <name> '<spec json>'"
