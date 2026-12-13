"""Sends realistic traffic to the prediction API (demo and load test).

Rows come from the held-out test set (or are shifted with --drift to trigger the drift alert).
A share of the predictions receives its ground-truth label through /feedback, as the real label
would arrive 30 days after the renewal date.

Usage: python manage.py simulate-traffic [--url http://localhost:8100] --n 500 [--drift] [--feedback 0.5]
Inside the orchestrator container the default URL is http://serving-prod:8100 (from SERVING_URLS)."""
from __future__ import annotations

import argparse
import statistics
import time

import httpx
import numpy as np
import pandas as pd

from cofoundr.config import env
from cofoundr.pipeline.common import params, path


def default_url() -> str:
    """SIMULATE_URL, else the first of SERVING_URLS (set in the orchestrator container to http://serving-prod:8100,...),
    else the prod API on this machine."""
    urls = [u.strip() for u in env("SERVING_URLS", "").split(",") if u.strip()]
    return env("SIMULATE_URL", urls[0] if urls else "http://localhost:8100")


def shift(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    df["activity_pct"] = (df.activity_pct * rng.uniform(0.1, 0.5, len(df))).clip(0, 1)
    df["activity_trend"] = (df.activity_trend * rng.uniform(0.2, 0.6, len(df))).clip(0, 3)
    df["auto_renew"] = (rng.random(len(df)) < 0.3).astype(int)
    df["is_churn"] = np.where(rng.random(len(df)) < 0.4, 1, df.is_churn)
    return df


def main(argv: list[str] | None = None) -> dict:
    a = argparse.ArgumentParser()
    a.add_argument("--url", default=default_url(), help="API to call (default: SIMULATE_URL, first of SERVING_URLS, or http://localhost:8100)")
    a.add_argument("--n", type=int, default=300)
    a.add_argument("--drift", action="store_true")
    a.add_argument("--feedback", type=float, default=0.5, help="share of predictions that receive their label")
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    feats = params()["features"]["list"]
    test = pd.read_csv(path("data/processed/test.csv"))
    rows = test.sample(a.n, replace=len(test) < a.n, random_state=a.seed)
    if a.drift:
        rows = shift(rows, rng)
    lat, errors, labelled = [], 0, 0
    with httpx.Client(base_url=a.url, timeout=10) as c:
        for _, r in rows.iterrows():
            payload = {"customer_id": int(r.customer_id), "features": {f: (int(r[f]) if f in ("auto_renew", "n_cancellations") else float(r[f])) for f in feats}}
            t = time.perf_counter()
            resp = c.post("/predict", json=payload)
            lat.append((time.perf_counter() - t) * 1000)
            if resp.status_code != 200:
                errors += 1
                continue
            if rng.random() < a.feedback:
                c.post("/feedback", json={"request_id": resp.json()["request_id"], "actual_churn": int(r.is_churn)})
                labelled += 1
    out = {"sent": a.n, "errors": errors, "labelled": labelled, "drift": a.drift, "latency_ms_p50": round(statistics.median(lat), 1),
           "latency_ms_p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 1)}
    print(out)
    return out


if __name__ == "__main__":
    main()
