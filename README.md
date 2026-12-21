# Soccer player trajectory prediction

A single-player GRU forecasts the next two seconds of motion from 20
SkillCorner observations. The experiment evaluates 95% conformal regions
using joint coverage, mean area and position error.

[View the experiment dashboard](https://muratbek-kebtarum.github.io/soccer_player_trajectory_prediction/)

## Reproduce the experiment

Use Python 3.13 and a CUDA-enabled PyTorch environment. Install
requirements-remote.txt and put the 20 public SkillCorner match directories
in data/raw. Run the following stages separately, checking pilot results
before starting the full training.

```sh
export PYTHONPATH="$PWD/src"
python -m soccer_trajectory.gru prepare --raw data/raw --cache data/cache
python -m soccer_trajectory.gru split --cache data/cache --out runs/split.json
python remote.py pilot
python remote.py train
python remote.py evaluate
```

## Publish aggregate results

Run `python dashboard/import_results.py runs/summary.json` and review the
diff of dashboard/results.json. Publish only validated numeric aggregates.
Keep the raw files, checkpoints, environment reports and logs private.
GitHub Actions tests the public data schema and exports a static marimo
dashboard. Only successful main branch builds deploy to Pages.
