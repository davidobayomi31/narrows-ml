# Narrows ML: yellow perch habitat on Lake Simcoe

Can public fish sightings and a depth map rank which parts of Lake Simcoe are better yellow perch habitat? This is a prototype for [Narrows](https://apps.apple.com/app/narrows/id6788090227), a live boating app.

**Result: not yet.** With the 27 usable perch locations available, neither model reliably beats a one-line depth rule. The pipeline and evaluation work; the data is the bottleneck.

## Results

Spatial block cross-validation (5 km blocks, 5 folds, 20 repeats) on 88 lake cells, 27 with perch.

| Method | AUC | 95% range | PR-AUC (guessing = 0.31) | AUC with a random split |
|---|---|---|---|---|
| Depth rule: 2-10 m, no learning | **0.614** | 0.50-0.73 | 0.374 | 0.614 |
| Past-sightings density map | 0.499 | 0.30-0.66 | 0.340 | 0.588 |
| Logistic regression | 0.551 | 0.37-0.74 | 0.365 | 0.534 |
| Gradient boosting | 0.560 | 0.38-0.71 | 0.397 | 0.570 |

- AUC 0.5 is a coin flip. Both models' ranges include 0.5.
- Logistic regression minus depth rule: -0.24 to +0.12, so there is no evidence of an improvement.
- The number of records in a cell predicts perch better (0.676) than any habitat model. Perch turn up where people report more fish, so uneven effort is still in the labels.
- The past-sightings map drops from 0.588 to 0.499 once whole areas are held out. That is spatial leakage.
- 27% of held-out perch cells fall in the logistic model's top 10% of the lake (chance is 10%). Treat this with caution: it also rewards predicting "near shore", where people are.

![Map](reports/habitat_map.png)

**The score is a relative habitat ranking, not a chance of catching a fish.** There is no data on effort, gear, skill, time of day or empty trips.

## How it works

1. `src/fetch_observations.py` downloads 1,589 fish records from GBIF (which includes iNaturalist).
2. `src/build_depth.py` turns Simcoe County's depth image into a depth grid. Check on 38 unseen pixels: median error 0.27 m, 90th percentile 1.59 m, worst 6.93 m.
3. `src/build_table.py` cuts the lake into 3,100 cells of about 500 m, computes depth, slope and distance to shore, and attaches sightings.
4. `src/train.py` runs baselines, models and evaluation, then draws the map.

Labels: 1 = yellow perch recorded in the cell; 0 = only other fish recorded (target-group background). A 0 does not mean perch are absent.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/fetch_observations.py
.venv/bin/python src/build_depth.py
.venv/bin/python src/build_table.py
.venv/bin/python src/train.py
```

## Limitations

- **Very little data.** Of 144 perch records, 67 are in the lake with a location known to within 500 m, and they fall in 27 cells.
- **Nearshore bias.** Cells with records are about 2 m deep (median); the lake's median cell is about 11.5 m. Scores for deep water are extrapolation.
- **Missing drivers.** No weeds, bottom type, water temperature or season. All months are pooled.
- **The depth rule was chosen from general fishing knowledge, but after looking at summary medians,** so it is not a fully blind baseline.
- **Coarse location.** Shore and dock sightings are moved up to 400 m to the nearest lake cell.

## What would help most

1. "Fished here, no luck" reports in Narrows, which would give real absences and effort.
2. Provincial netting survey data, where effort is recorded.
3. Weed and bottom-type maps, and season.

A bigger model is not on this list on purpose.

## Data credits

Sightings: GBIF.org and contributing datasets, including iNaturalist (each record carries its own licence). Depth: The Corporation of the County of Simcoe. For reference only, not for navigation.
