# ETA Challenge — Submission

Predicting NYC Yellow Taxi trip duration in seconds given pickup zone, dropoff zone, timestamp, and passenger count.

**Dev MAE: ~290s | Baseline: ~351s (367s on Eval)**

---

## Approach

The baseline is a 6-feature XGBoost model that treats zone IDs as raw integers. The first thing I noticed: a simple zone-pair lookup table (10 lines, no ML) already scores ~300s — better than the baseline's ~350s. This told me the baseline was underfitting the spatial structure, not that the problem is easy.

My approach: fix the spatial representation first (zone-pair target encoding), then add better time features, then scale up data. No deep learning — all tabular.

---

## What I Tried (in order)

### v1 — LightGBM + zone-pair target encoding + time features (Dev MAE: 293s)

**Key insight:** Zone IDs are opaque integers to the model. JFK → Midtown and Midtown → JFK look like `(132, 162)` and `(162, 132)` — the model has no idea they represent specific routes with predictable durations.

Fix: precompute median and mean trip duration for every `(pickup_zone, dropoff_zone)` pair from the full 37M-row training set, then use these as features. This collapses a 265×265 zone-pair space into two calibrated floats per request.

Also switched from XGBoost to LightGBM (faster, leaf-wise splits tend to outperform depth-wise on this data), and added:
- Rush hour flag (7-9am and 5-7pm weekdays)
- Late night flag (10pm-5am)
- Weekend flag
- Half-hour bucket (finer than hourly)
- Log count of training trips for each zone pair (reliability signal)
- Pickup zone median as fallback for unseen pairs

Result: 293s Dev MAE. The zone-pair lookup alone drove most of the gain.

---

### v2 — Add dropoff zone median + 5M training sample (Dev MAE: 290s)

Added `do_median` (median trip duration by dropoff zone) to mirror the existing `pu_median`. The model already had pickup-zone signal; dropoff matters too — some zones are consistently hard to reach.

Also increased training data from 1M to 5M rows. The full 37M-row dataset exceeded available RAM, so I used memory-efficient row-group sampling via pyarrow's `ParquetFile.iter_batches`. Lookup tables are still computed from all 37M rows for accurate zone-pair statistics.

Result: 290.1s Dev MAE. Modest but consistent improvement.

---

### v3 — Sin/cos cyclical time encoding (Dev MAE: 292.0s — reverted)

**Hypothesis:** Raw `hour` and `dow` integers are ordinal, not circular. Tree models struggle at the midnight boundary — they'd need two separate splits to capture that hour 23 and hour 0 are adjacent. Sin/cos encoding folds the boundary.

Added `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` alongside the raw features.

Result: 292.0s — slight regression from 290.1s. **Reverted.**

**Why it didn't help:** LightGBM's leaf-wise splitting can already approximate circular boundaries through multiple splits across `hour`. The raw integer `hour` (plus `half_hour` and the binary flags) gives the model enough signal. Adding 4 more features introduced noise without meaningfully reducing the midnight discontinuity problem on this dataset.

---

### Experiment that failed: zone centroid Euclidean distance (reverted)

Downloaded the NYC TLC taxi zone shapefile and computed zone polygon centroids (NY State Plane coordinates). Added Euclidean distance between pickup and dropoff centroids as a feature.

Result: 293.7s — slightly worse than without it. Reverted.

**Why it didn't help:** The zone-pair median already encodes distance implicitly. A trip from zone 132 (JFK) to zone 162 (Midtown) has a very specific historical median — the centroid distance adds no information the lookup table doesn't already know. It would only help for zone pairs with no training history, which are rare given 37M trips.

---

## What I'd Try Next

1. **Train on the full 37M rows** — 5M is ~14% of training data. Polars or chunked pyarrow reads could handle the full set without OOM.

2. **NOAA weather data** — NCEI provides hourly weather for JFK/LGA/EWR. Rain and snow measurably slow NYC traffic. This would require a timestamp join but should help the model distinguish "rainy Monday morning" from "dry Monday morning."

3. **Zone-pair × time-of-day interaction** — the lookup table averages over all times. A JFK→Midtown trip takes 45 min normally but 90 min in rush hour. Computing medians per `(pickup_zone, dropoff_zone, hour_bucket)` would capture this.

4. **Sequence model or embedding approach** — treat zones as categorical embeddings learned jointly with trip duration. This lets the model discover spatial relationships (zone 132 is near zone 138) without precomputing centroids.

5. **Outlier clipping on the target** — the training data has valid trips up to 3 hours. Very long trips may skew the model. Winsorizing at the 99th percentile could help.

---

## Repo Structure

```
predict.py          submission entry point (fixed signature)
train.py            training script — runs in ~3 min on CPU with 5M sample
baseline.py         original starter baseline (kept for reference)
grade.py            local scoring harness (mirrors Gobblecube's grader)
model.pkl           trained artifact (LightGBM model + lookup tables)
requirements.txt
Dockerfile
data/
  download_data.py  fetches + cleans NYC TLC 2023 data (streaming, low-RAM)
  schema.md
  taxi_zones/       NYC TLC zone shapefile (for centroid experiments)
```

## How to Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python data/download_data.py   # one-time ~500MB download
python train.py                # trains on 5M sample, writes model.pkl (~3 min CPU)
python grade.py                # scores on 50k Dev sample, prints MAE
```

## Tooling

Built with Claude Code (claude-sonnet-4-6) as the primary pair-programming tool. All experiments, feature ideas, and debugging were done collaboratively with Claude Code in the terminal. The git log reflects real iteration — earlier commits have worse scores.
