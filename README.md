# ETA Challenge — Submission

Predicting NYC Yellow Taxi trip duration in seconds given pickup zone, dropoff zone, timestamp, and passenger count.

**Dev MAE: ~285s | Baseline: ~351s (367s on Eval)**

> Best result: 285.3s (v5 — target winsorization at 99th percentile)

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

### v4 — Zone-pair × hour-bucket interaction (Dev MAE: 289.9s)

**Key insight:** The `zp_median` feature averages trip duration over all times of day. A JFK→Midtown trip is ~45 min at 2am but ~90 min in morning rush — the single median splits the difference and serves neither case well.

Fix: compute a median per `(pickup_zone, dropoff_zone, hour // 3)` — 8 three-hour buckets (0-3am, 3-6am, …, 9pm-midnight). This gives the model a time-aware lookup for every route without the sparsity that per-hour buckets would cause (8 buckets × 44k pairs = ~353k keys vs 37M trips = ~105 samples/key on average).

Fallback chain: `(pu, do, hour_bucket)` → `(pu, do)` → `pu_median` → global. Rare zone pairs at unusual hours gracefully fall back to the time-averaged pair median.

Result: 289.9s Dev MAE. Modest improvement from 290.1s — the base `zp_median` already captures most route-level signal; time-of-day adds the margin.

---

### v5 — Target winsorization at 99th percentile (Dev MAE: 285.3s)

**Key insight:** The training set (after cleaning) still contains trips up to 3 hours. The 99th percentile is ~3,992s (~66 min). These rare long trips skew every split LightGBM considers — the model wastes capacity trying to predict outliers that appear in only 1% of trips.

Fix: clip `y_train` at the 99th percentile before fitting. Predictions at inference are uncapped — this is purely a training signal adjustment, not output truncation.

Result: **285.3s** — a 4.6s drop from 289.9s. The biggest single gain since zone-pair target encoding. The 99th percentile (~66 min) is well above any legitimate taxi trip, so we're not hiding real signal — we're reducing noise from extreme cases that the model can't generalize from anyway.

---

### Experiment that failed: num_leaves=255 (reverted)

Doubled model capacity from 127 to 255 leaves. Result: 285.5s — 0.2s worse than 127 leaves. **Reverted.**

**Why it didn't help:** At 5M training rows, 127 leaves is already enough capacity to fit the data well. More leaves at the same tree count doesn't add signal — it fragments splits across cells that don't have enough data density to improve. With a full 37M-row training set, 255 leaves might help.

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
