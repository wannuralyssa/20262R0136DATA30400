#!/usr/bin/env bash
# Reproduces submissions/2024320353_final.csv from the raw data in project_release/
set -e
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute final_project.ipynb \
  --output final_project_executed.ipynb --ExecutePreprocessor.timeout=-1
echo "Done -> submissions/2024320353_final.csv"
