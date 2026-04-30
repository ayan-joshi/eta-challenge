#!/usr/bin/env python
"""One-time download & cleanup of NYC TLC 2023 yellow-taxi data.

Produces:
    data/train.parquet       -- 11.5 months of 2023, ~37M trips after cleaning
    data/dev.parquet         -- last 2 weeks of 2023, ~1M trips (for local grading)
    data/sample_1M.parquet   -- 1M-row subset of train for fast iteration

The held-out Eval set (a 2024 slice) is kept by Gobblecube and never distributed.

Takes ~5 minutes on a fast connection, ~20 minutes on a slow one.
"""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
MONTHS = [f"2023-{m:02d}" for m in range(1, 13)]

DATA_DIR = Path(__file__).parent
RAW_DIR = DATA_DIR / "raw"

CUTOFF = pd.Timestamp("2023-12-18")   # dev = last ~2 weeks of Dec
SAMPLE_SIZE = 1_000_000


def download_month(yyyymm: str) -> Path:
    RAW_DIR.mkdir(exist_ok=True)
    url = f"{BASE_URL}/yellow_tripdata_{yyyymm}.parquet"
    out = RAW_DIR / f"yellow_{yyyymm}.parquet"
    if out.exists():
        print(f"  cached   {out.name}")
        return out
    print(f"  fetching {url}")
    urlretrieve(url, out)
    return out


def clean_month(p: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read, clean, and split one monthly file into train/dev. Low-memory."""
    df = pd.read_parquet(
        p,
        columns=[
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "PULocationID",
            "DOLocationID",
            "passenger_count",
        ],
    )
    duration = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds()

    clean_df = pd.DataFrame({
        "pickup_zone":      df["PULocationID"].astype("int32"),
        "dropoff_zone":     df["DOLocationID"].astype("int32"),
        "requested_at":     df["tpep_pickup_datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "passenger_count":  df["passenger_count"].fillna(1).astype("int8"),
        "duration_seconds": duration.astype("float64"),
        "_ts":              df["tpep_pickup_datetime"],
    })

    mask = (
        (clean_df["duration_seconds"] >= 30)
        & (clean_df["duration_seconds"] <= 3 * 3600)
        & (clean_df["pickup_zone"].between(1, 265))
        & (clean_df["dropoff_zone"].between(1, 265))
        & (clean_df["_ts"].dt.year == 2023)
    )
    clean_df = clean_df.loc[mask]
    train = clean_df[clean_df["_ts"] < CUTOFF].drop(columns=["_ts"]).reset_index(drop=True)
    dev   = clean_df[clean_df["_ts"] >= CUTOFF].drop(columns=["_ts"]).reset_index(drop=True)
    return train, dev


def main() -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Explicit schema so ParquetWriter never infers from an empty chunk.
    SCHEMA = pa.schema([
        ("pickup_zone",      pa.int32()),
        ("dropoff_zone",     pa.int32()),
        ("requested_at",     pa.string()),
        ("passenger_count",  pa.int8()),
        ("duration_seconds", pa.float64()),
    ])

    print("Step 1: download monthly parquets")
    paths = [download_month(m) for m in MONTHS]

    print("\nStep 2: clean & combine (streaming — one month at a time)")
    train_total = dev_total = 0
    train_out = DATA_DIR / "train.parquet"
    dev_out   = DATA_DIR / "dev.parquet"

    with pq.ParquetWriter(train_out, SCHEMA) as train_writer, \
         pq.ParquetWriter(dev_out,   SCHEMA) as dev_writer:
        for p in paths:
            print(f"  processing {p.name}...")
            train_chunk, dev_chunk = clean_month(p)
            train_total += len(train_chunk)
            dev_total   += len(dev_chunk)
            train_writer.write_table(pa.Table.from_pandas(train_chunk, schema=SCHEMA, preserve_index=False))
            dev_writer.write_table(  pa.Table.from_pandas(dev_chunk,   schema=SCHEMA, preserve_index=False))

    print(f"  train.parquet: {train_total:,} rows")
    print(f"  dev.parquet:   {dev_total:,} rows")

    print("\nStep 3: 1M-row training sample (memory-efficient)")
    pf = pq.ParquetFile(train_out)
    n_target = min(SAMPLE_SIZE, train_total)
    rng = np.random.default_rng(42)
    chunks = []
    collected = 0
    for batch in pf.iter_batches(batch_size=500_000):
        chunk = batch.to_pandas()
        need = n_target - collected
        if need <= 0:
            break
        take = min(need, max(1, int(len(chunk) * n_target / train_total)))
        idx = rng.choice(len(chunk), size=min(take, len(chunk)), replace=False)
        chunks.append(chunk.iloc[idx])
        collected += len(chunks[-1])
    sample = pd.concat(chunks, ignore_index=True)
    sample.to_parquet(DATA_DIR / "sample_1M.parquet", index=False)
    print(f"  sample_1M.parquet: {len(sample):,} rows")

    print("\nDone. Next: `python baseline.py`")


if __name__ == "__main__":
    main()
