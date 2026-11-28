#!/usr/bin/env bash
# Reproduce the full project end to end. Stages 1-4 download and build data (~1 h);
# stages 5-12 train, evaluate, explain, build the analytics layer and the slide deck (~2-3 h on 4 CPUs).
set -euo pipefail
cd "$(dirname "$0")"
python src/download_bts.py --start 2022-01 --end 2023-12
python src/download_noaa.py
python src/validate_station_map.py
python src/inspect_bts.py
(cd src && python build_weather_table.py)
python src/merge_flights_weather.py
python src/preprocess.py
python src/features.py
pytest -q tests/test_leakage.py
python src/feature_report.py
cd src
python make_model_data.py
python eda.py
python feature_selection.py
python segmentation.py
python classification.py
python regression.py
python explain.py
python oas.py
python analytics.py
python deck_data.py
python deck_text.py
cd ../deck && npm install --silent && node build_deck.js
