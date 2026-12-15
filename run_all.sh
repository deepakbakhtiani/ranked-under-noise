#!/usr/bin/env bash
# Reproduces every number in the paper from config.yaml.
set -euo pipefail
python -m pytest -q
python -m rankednoise.run --config config.yaml
echo "Done. Results are in outputs/. Open the demo with: streamlit run app.py"
