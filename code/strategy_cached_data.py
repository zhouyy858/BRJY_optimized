#!/usr/bin/env python3
"""使用本地5分钟缓存和Fuyao日线构建策略数据，避免实验阶段重复登录行情源。"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from max_return_strategy import fetch_fuyao, gate_series, load_fuyao_key  # noqa: E402


def load_cached_inputs(start="2022-01-01", end="2026-12-11", minute_cache="/tmp/brjy_5m_qfq_2020.csv"):
    key = load_fuyao_key()
    stock = fetch_fuyao("/api/a-share/prices/historical", "000710.SZ", "2021-01-01", end, key, "forward")
    stock_raw = fetch_fuyao("/api/a-share/prices/historical", "000710.SZ", "2021-01-01", end, key)
    sse = fetch_fuyao("/api/a-share-index/prices/historical", "000001.SH", start, end, key)
    gene = fetch_fuyao("/api/a-share-index/prices/historical", "885578.TI", start, end, key)

    minute = pd.read_csv(minute_cache, parse_dates=["date"])
    minute["hhmm"] = minute["time"].astype(str).str[8:12].astype(int)
    bars_1455 = minute[minute["hhmm"] <= 1455]
    intraday = bars_1455.groupby("date", as_index=False).agg(
        p_b=("close", "last"),
        cum_volume=("volume", "sum"),
        cum_amount=("amount", "sum"),
    )
    close_1500 = minute[minute["hhmm"] == 1500].groupby("date", as_index=False).agg(close_b=("close", "last"))
    intraday = intraday.merge(close_1500, on="date", how="left")
    stock_raw = stock_raw[["date", "close"]].rename(columns={"close": "close_raw"})
    data = stock.merge(intraday, on="date", how="inner").merge(stock_raw, on="date", how="left")
    data = data.sort_values("date").reset_index(drop=True)
    data["scale"] = data["close"] / data["close_raw"]
    data["p"] = data["p_b"] / data["scale"]
    data["prev_close"] = data["close"].shift(1)
    data["day_pct"] = data["p"] / data["prev_close"] - 1
    data["vol_ratio"] = data["cum_volume"] / data["volume"].shift(1).rolling(20).mean()
    data["vwap"] = data["cum_amount"] / data["cum_volume"] / data["scale"]
    tr = np.maximum(
        data["high"] - data["low"],
        np.maximum((data["high"] - data["prev_close"]).abs(), (data["low"] - data["prev_close"]).abs()),
    )
    data["atr14"] = tr.rolling(14).mean().shift(1)
    prior19 = data["close"].shift(1).rolling(19).sum()
    ma20_current = (prior19 + data["p"]) / 20
    ma20_prior = data["close"].rolling(20).mean().shift(1)
    data["ma20_slope_ok"] = ma20_current > ma20_prior.shift(5)
    data["m20_dist_atr"] = (data["p"] / ma20_current - 1) / (data["atr14"] / data["p"])
    prior_delta = data["close"].diff().shift(1)
    gains = prior_delta.clip(lower=0).rolling(14).sum() + (data["p"] - data["prev_close"]).clip(lower=0)
    losses = (-prior_delta.clip(upper=0)).rolling(14).sum() + (data["prev_close"] - data["p"]).clip(lower=0)
    data["rsi14"] = 100 - 100 / (1 + gains / losses.replace(0, np.nan))

    gene_prev = gene[["date", "close"]].copy()
    gene_prev["gene_ret5"] = gene_prev["close"].shift(1) / gene_prev["close"].shift(6) - 1
    data = data.merge(gene_prev[["date", "gene_ret5"]], on="date", how="left")
    data["stock_ret5"] = data["p"] / data["close"].shift(5) - 1
    data["rel5"] = data["stock_ret5"] - data["gene_ret5"]

    dates = data["date"]
    gates = {
        "sse": gate_series(sse, 30, dates),
        "gene": gate_series(gene, 30, dates),
    }
    ma = {}
    for fast, slow in ((3, 20), (3, 30), (3, 60), (5, 20), (5, 30), (5, 60), (10, 20), (10, 30), (10, 60)):
        prior_sum = data["close"].shift(1).rolling(fast - 1).sum()
        ma[(fast, "fast")] = ((prior_sum + data["p"]) / fast).to_numpy(dtype=float)
        prior_sum_slow = data["close"].shift(1).rolling(slow - 1).sum()
        ma[(slow, "slow")] = ((prior_sum_slow + data["p"]) / slow).to_numpy(dtype=float)
        ma[fast] = ma[(fast, "fast")]
        ma[slow] = ma[(slow, "slow")]

    mask = data["date"] >= pd.Timestamp(start)
    data = data[mask].reset_index(drop=True)
    gates = {name: values[-len(data):] for name, values in gates.items()}
    ma = {key_: values[-len(data):] for key_, values in ma.items()}
    return data, gates, ma
