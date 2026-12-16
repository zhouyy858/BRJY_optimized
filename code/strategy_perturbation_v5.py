#!/usr/bin/env python3
"""最优策略参数邻域、随机扰动与收益块状重采样。"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from max_return_strategy import compute_stats, fetch_fuyao, gate_series, load_fuyao_key  # noqa: E402
from strategy_cached_data import load_cached_inputs  # noqa: E402
from strategy_optimizer_v3 import run_config  # noqa: E402


BASE = {
    "gate_mode": "sse_gene",
    "fast": 5,
    "slow": 20,
    "entry": 1.0,
    "up_thr": 0.02,
    "sell_step": 0.35,
    "down_thr": 0.07,
    "buy_step": 1.0,
    "entry_vol_min": 0.7,
    "entry_vol_max": 2.0,
    "entry_vwap": False,
    "entry_max_day_pct": 0.05,
    "buy_vol_max": None,
    "atr_stop": 2.25,
    "up_atr_mult": 0.4,
    "down_atr_mult": None,
    "reentry_above_stop_peak": True,
    "entry_cross_buffer": 0.0025,
    "strength_low": None,
    "strength_atr": 0.5,
    "sell_mode": "baseline",
    "entry_ma20_slope": False,
    "entry_rsi_max": None,
    "entry_rel5_min": None,
    "cost": 0.001,
    "limit_block": True,
}


LEVELS = {
    "fast": [3, 5, 10],
    "slow": [20, 30, 60],
    "sse_ma": [20, 22, 25, 28, 30, 32, 35, 40],
    "gene_ma": [45, 50, 55, 58, 60, 62, 65, 70, 75],
    "entry_vol_min": [0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0],
    "entry_vol_max": [1.5, 1.75, 1.9, 2.0, 2.1, 2.25, 2.5],
    "entry_max_day_pct": [0.03, 0.04, 0.045, 0.05, 0.055, 0.06, 0.07],
    "atr_stop": [1.5, 1.75, 2.0, 2.25, 2.5],
    "up_thr": [0.015, 0.018, 0.02, 0.022, 0.025, 0.03],
    "sell_step": [0.25, 0.3, 0.35, 0.4, 0.45],
    "down_thr": [0.05, 0.06, 0.07, 0.08, 0.09],
    "buy_step": [0.65, 0.75, 0.85, 1.0],
    "up_atr_mult": [None, 0.3, 0.4, 0.5, 0.6],
    "entry_cross_buffer": [None, 0.0, 0.001, 0.0025, 0.005, 0.0075, 0.01],
}


def evaluate_real(data, gates, ma, cfg, masks):
    net, positions, trades, _, _ = run_config(data, gates, ma, dict(cfg, limit_block=True))
    out = {"config": dict(cfg), "trades": trades}
    for name, mask in masks.items():
        out[name] = compute_stats(net, data["date"], mask=mask, position=positions)
    return out, net, positions


def brief(row):
    return {
        "config": row["config"],
        "trades": row["trades"],
        "train": row["train"],
        "validation": row["validation"],
        "holdout": row["holdout"],
        "full": row["full"],
    }


def score(row):
    return 0.4 * row["train"]["annual_return"] + 0.6 * row["validation"]["annual_return"]


def make_gates(sse, gene, sse_ma, gene_ma, dates):
    return {
        "sse": gate_series(sse, sse_ma, dates),
        "gene": gate_series(gene, gene_ma, dates),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random-runs", type=int, default=1500)
    ap.add_argument("--bootstrap-runs", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out", default="/tmp/strategy_perturbation_v5.json")
    args = ap.parse_args()

    start, end = "2022-01-01", "2026-12-11"
    data, _, ma = load_cached_inputs(start=start, end=end)
    masks = {
        "train": (data["date"] <= pd.Timestamp("2023-12-31")).to_numpy(),
        "validation": (
            (data["date"] >= pd.Timestamp("2024-01-01"))
            & (data["date"] <= pd.Timestamp("2025-12-31"))
        ).to_numpy(),
        "holdout": (data["date"] >= pd.Timestamp("2026-01-01")).to_numpy(),
        "full": np.ones(len(data), dtype=bool),
    }
    key = load_fuyao_key()
    sse = fetch_fuyao("/api/a-share-index/prices/historical", "000001.SH", start, end, key)
    gene = fetch_fuyao("/api/a-share-index/prices/historical", "885578.TI", start, end, key)
    gate_cache = {
        (sse_ma, gene_ma): make_gates(sse, gene, sse_ma, gene_ma, data["date"])
        for sse_ma in LEVELS["sse_ma"]
        for gene_ma in LEVELS["gene_ma"]
    }

    base_cfg = dict(BASE)
    center_gate = (25, 60)
    base_row, base_net, base_pos = evaluate_real(data, gate_cache[center_gate], ma, base_cfg, masks)

    one_at_a_time = {}
    for name, values in LEVELS.items():
        items = []
        for value in values:
            cfg = dict(base_cfg)
            sse_ma, gene_ma = center_gate
            if name == "sse_ma":
                sse_ma = value
            elif name == "gene_ma":
                gene_ma = value
            else:
                cfg[name] = value
            row, _, _ = evaluate_real(data, gate_cache[(sse_ma, gene_ma)], ma, cfg, masks)
            items.append(brief(row))
        one_at_a_time[name] = items

    rng = random.Random(args.seed)
    random_rows = []
    seen = set()
    while len(random_rows) < args.random_runs:
        cfg = dict(base_cfg)
        cfg["fast"] = rng.choice([3, 5, 10])
        cfg["slow"] = rng.choice([20, 30, 60])
        if cfg["fast"] >= cfg["slow"]:
            continue
        sse_ma = rng.choice([20, 22, 25, 28, 30, 32])
        gene_ma = rng.choice([55, 58, 60, 62, 65])
        cfg["entry_vol_min"] = rng.choice([0.65, 0.7, 0.75])
        cfg["entry_vol_max"] = rng.choice([1.75, 1.9, 2.0, 2.1, 2.25])
        cfg["entry_max_day_pct"] = rng.choice([0.04, 0.045, 0.05, 0.055, 0.06])
        cfg["atr_stop"] = rng.choice([2.0, 2.25, 2.5])
        cfg["up_thr"] = rng.choice([0.015, 0.02, 0.025])
        cfg["sell_step"] = rng.choice([0.3, 0.35, 0.4])
        cfg["down_thr"] = rng.choice([0.06, 0.07, 0.08])
        cfg["buy_step"] = rng.choice([0.75, 0.85, 1.0])
        cfg["up_atr_mult"] = rng.choice([0.3, 0.4, 0.5])
        cfg["entry_cross_buffer"] = rng.choice([0.001, 0.0025, 0.005])
        cfg["reentry_above_stop_peak"] = rng.choice([False, True])
        signature = tuple((key_, cfg[key_]) for key_ in sorted(cfg)) + ((sse_ma, gene_ma),)
        if signature in seen:
            continue
        seen.add(signature)
        row, _, _ = evaluate_real(data, gate_cache[(sse_ma, gene_ma)], ma, cfg, masks)
        row["gate_ma"] = [sse_ma, gene_ma]
        random_rows.append(row)

    valid = [
        row for row in random_rows
        if row["train"]["max_drawdown"] >= -0.20
        and row["validation"]["max_drawdown"] >= -0.20
        and row["full"]["max_drawdown"] >= -0.20
    ]
    valid.sort(key=score, reverse=True)
    robust_best = valid[0]
    returns = np.asarray(base_net, dtype=float)
    bootstrap = []
    boot_rng = np.random.default_rng(args.seed)
    for block in (5, 10, 20):
        paths = []
        n = len(returns)
        for _ in range(args.bootstrap_runs):
            chunks = []
            while sum(len(chunk) for chunk in chunks) < n:
                start_i = int(boot_rng.integers(0, n - block + 1))
                chunks.append(returns[start_i:start_i + block])
            sample = np.concatenate(chunks)[:n]
            equity = np.cumprod(1 + sample)
            drawdown = equity / np.maximum.accumulate(equity) - 1
            total = equity[-1] - 1
            annual = (1 + total) ** (252 / n) - 1 if total > -1 else -1.0
            paths.append((total, annual, float(drawdown.min())))
        arr = np.asarray(paths)
        bootstrap.append({
            "block": block,
            "total_return_p05": round(float(np.quantile(arr[:, 0], 0.05)), 4),
            "total_return_p50": round(float(np.quantile(arr[:, 0], 0.50)), 4),
            "annual_return_p05": round(float(np.quantile(arr[:, 1], 0.05)), 4),
            "annual_return_p50": round(float(np.quantile(arr[:, 1], 0.50)), 4),
            "max_drawdown_p50": round(float(np.quantile(arr[:, 2], 0.50)), 4),
            "max_drawdown_p95": round(float(np.quantile(arr[:, 2], 0.05)), 4),
        })

    stress = []
    for cost in (0.001, 0.002, 0.003, 0.004, 0.005):
        row, _, _ = evaluate_real(data, gate_cache[center_gate], ma, dict(base_cfg, cost=cost), masks)
        stress.append(brief(row))

    payload = {
        "base": brief(base_row),
        "base_score": round(score(base_row), 4),
        "one_at_a_time": one_at_a_time,
        "random_summary": {
            "runs": len(random_rows),
            "valid_count": len(valid),
            "valid_rate": round(len(valid) / len(random_rows), 4),
            "holdout_positive_rate": round(
                sum(row["holdout"]["total_return"] > 0 for row in valid) / max(1, len(valid)), 4
            ),
            "full_return_p50": round(float(np.median([row["full"]["total_return"] for row in valid])), 4),
            "max_drawdown_p95": round(float(np.quantile([row["full"]["max_drawdown"] for row in valid], 0.05)), 4),
        },
        "robust_best": brief(robust_best),
        "robust_best_gate_ma": robust_best["gate_ma"],
        "robust_best_score": round(score(robust_best), 4),
        "top20": [brief(row) | {"gate_ma": row["gate_ma"]} for row in valid[:20]],
        "bootstrap": bootstrap,
        "cost_stress": stress,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    print(args.out)


if __name__ == "__main__":
    main()
