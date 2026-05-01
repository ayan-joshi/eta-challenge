"""Submission interface — loaded by Gobblecube's grader.

Loads model.pkl (dict with LightGBM model + zone-pair lookup tables + centroids)
and predicts trip duration in seconds.
"""

from __future__ import annotations

import math
import pickle
from datetime import datetime
from pathlib import Path

import pandas as pd

_MODEL_PATH = Path(__file__).parent / "model.pkl"

with open(_MODEL_PATH, "rb") as _f:
    _ART = pickle.load(_f)

_MODEL           = _ART["model"]
_PAIR_MEDIAN     = _ART["pair_median"]
_PAIR_MEAN       = _ART["pair_mean"]
_PAIR_COUNT      = _ART["pair_count"]
_PAIR_HOUR_MED   = _ART["pair_hour_median"]
_PU_MEDIAN       = _ART["pu_median"]
_DO_MEDIAN       = _ART["do_median"]
_GLOBAL_MED      = _ART["global_median"]


def predict(request: dict) -> float:
    """Predict trip duration in seconds.

    Input:
        pickup_zone     int   NYC taxi zone 1-265
        dropoff_zone    int
        requested_at    str   ISO 8601 datetime
        passenger_count int
    """
    ts   = datetime.fromisoformat(request["requested_at"])
    pu   = int(request["pickup_zone"])
    do   = int(request["dropoff_zone"])
    pair = (pu, do)
    hour = ts.hour
    dow  = ts.weekday()

    hour_bucket = hour // 3

    zp_med      = _PAIR_MEDIAN.get(pair, _PU_MEDIAN.get(pu, _GLOBAL_MED))
    zp_mean     = _PAIR_MEAN.get(pair, _PU_MEDIAN.get(pu, _GLOBAL_MED))
    zp_logcount = math.log1p(_PAIR_COUNT.get(pair, 0))
    zp_hour_med = _PAIR_HOUR_MED.get((pu, do, hour_bucket), zp_med)
    pu_med      = _PU_MEDIAN.get(pu, _GLOBAL_MED)
    do_med      = _DO_MEDIAN.get(do, _GLOBAL_MED)

    is_rush       = int(((7 <= hour < 9) or (17 <= hour < 19)) and dow < 5)
    is_late_night = int(hour >= 22 or hour < 5)
    is_weekend    = int(dow >= 5)
    half_hour     = hour * 2 + ts.minute // 30

    x = pd.DataFrame([[
        pu, do, hour, dow, ts.month, half_hour,
        is_rush, is_late_night, is_weekend,
        zp_med, zp_mean, zp_logcount, zp_hour_med, pu_med, do_med,
        int(request["passenger_count"]),
    ]], columns=[
        "pickup_zone", "dropoff_zone", "hour", "dow", "month", "half_hour",
        "is_rush", "is_late_night", "is_weekend",
        "zp_median", "zp_mean", "zp_logcount", "zp_hour_median", "pu_median", "do_median",
        "passenger_count",
    ])

    return float(_MODEL.predict(x)[0])
