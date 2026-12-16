#!/usr/bin/env python3
"""V6 仓位管理实验：固定上限与 ATR 波动率目标仓位。"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from max_return_strategy import compute_stats, fetch_fuyao, gate_series, load_fuyao_key  # noqa: E402
from strategy_cached_data import load_cached_inputs  # noqa: E402
from strategy_perturbation_v5 import BASE as V5_BASE  # noqa: E402


V6_BASE = dict(
    V5_BASE,
    extra_entry_filter=True,
    rel_min=0.0,
    low_gain_min=0.01,
    stall_lookback=5,
    stall_vr_min=1.8,
    stall_max_gain=0.01,
)

RECOMMENDED_DYNAMIC = {
    "name": "recommended_dynamic_v7",
    "cap_mode": "vol",
    "cap": 1.0,
    "floor": 0.75,
    "vol_target": 0.45,
    "sell_step": 0.35,
    "cap_rebalance_band": 0.10,
    "cap_step": 0.01,
}

OPTIMIZED_CANDIDATE = {
    "name": "optimized_candidate_v8",
    "cap_mode": "vol",
    "cap": 1.0,
    "floor": 0.80,
    "vol_target": 0.55,
    "sell_step": 0.425,
    "cap_rebalance_band": 0.10,
    "cap_step": 0.01,
}

STRONG_TREND_CANDIDATE = {
    "name": "strong_trend_candidate_v9",
    "cap_mode": "vol",
    "cap": 1.0,
    "floor": 0.80,
    "vol_target": 0.55,
    "sell_step": 0.425,
    "cap_rebalance_band": 0.10,
    "cap_step": 0.01,
    "strong_trend_cap": 1.0,
    "strong_rel5_min": 0.03,
    "strong_ma_gap_min": 0.005,
}

RISK_BALANCED_CANDIDATE = {
    "name": "risk_balanced_candidate_v10",
    "cap_mode": "vol",
    "cap": 1.0,
    "floor": 0.75,
    "vol_target": 0.55,
    "sell_step": 0.425,
    "cap_rebalance_band": 0.10,
    "cap_step": 0.01,
    "strong_trend_cap": 1.0,
    "strong_rel5_min": 0.04,
    "strong_ma_gap_min": 0.005,
}

SELECTED_GATE_MAS = (25, 50)
SELECTED_CANDIDATE = dict(
    STRONG_TREND_CANDIDATE,
    name="selected_candidate_v9_2_gene50",
    gate_ma=SELECTED_GATE_MAS,
    vol_sell_ref=2.0,
    vol_sell_power=0.5,
    vol_sell_min=0.30,
)


def enrich_v6(data, minute_cache):
    minute = pd.read_csv(minute_cache, parse_dates=["date"])
    minute["hhmm"] = minute["time"].astype(str).str[8:12].astype(int)
    bars = minute[minute["hhmm"] <= 1455].copy()
    intraday = bars.groupby("date", as_index=False).agg(low_b=("low", "min"))
    data = data.merge(intraday, on="date", how="left")
    data["low_1455"] = data["low_b"] / data["scale"]
    data["low_gain"] = data["p"] / data["low_1455"] - 1
    return data


def gate_values(gates, mode):
    if mode == "sse_gene":
        return gates["sse"] & gates["gene"]
    raise ValueError(f"当前仓位实验只支持 sse_gene，收到: {mode}")


def run_v6(data, gates, ma, cfg, record=False):
    p = data["p"].to_numpy(dtype=float)
    close = data["close"].to_numpy(dtype=float)
    prev = data["prev_close"].to_numpy(dtype=float)
    day_pct = data["day_pct"].to_numpy(dtype=float)
    vol_ratio = data["vol_ratio"].to_numpy(dtype=float)
    atr14 = data["atr14"].to_numpy(dtype=float)
    rel5 = data["rel5"].to_numpy(dtype=float)
    low_gain = data["low_gain"].to_numpy(dtype=float)
    prior_high = data["close"].shift(1).rolling(cfg["stall_lookback"]).max().to_numpy(dtype=float)
    gate_count = gates["sse"].astype(int) + gates["gene"].astype(int)
    base_trend = (p > ma[cfg["fast"]]) & (ma[cfg["fast"]] > ma[cfg["slow"]])
    trend_on = base_trend & (gate_count >= cfg.get("min_gates_hold", 2))
    entry_trend = base_trend & (gate_count == 2)

    net = np.zeros(len(data), dtype=float)
    positions = np.zeros(len(data), dtype=float)
    target_caps = np.zeros(len(data), dtype=float)
    actions = []
    pos = 0.0
    peak = np.nan
    armed = True
    trades = 0
    reentry_trigger = np.nan

    for i in range(len(data)):
        if not np.isfinite(p[i]) or not np.isfinite(close[i]) or p[i] <= 0:
            positions[i] = pos
            continue

        delta = 0.0
        reason = "hold"
        atr_pct = atr14[i] / p[i] if np.isfinite(atr14[i]) and p[i] > 0 else np.nan
        atr_vol = atr_pct * np.sqrt(252) if np.isfinite(atr_pct) else np.nan
        target_cap = cfg["cap"]
        if cfg["cap_mode"] == "vol" and np.isfinite(atr_vol):
            target_cap = min(cfg["cap"], max(cfg["floor"], cfg["vol_target"] / atr_vol))
            target_cap = np.floor((target_cap + 1e-12) / cfg["cap_step"]) * cfg["cap_step"]
        if gate_count[i] == 1:
            target_cap *= cfg.get("partial_gate_cap", 1.0)
        if cfg.get("weak_trend_cap") is not None and np.isfinite(rel5[i]):
            ma_gap = ma[cfg["fast"]][i] / ma[cfg["slow"]][i] - 1
            if rel5[i] < cfg["weak_rel5_min"] or ma_gap < cfg["weak_ma_gap_min"]:
                target_cap = min(target_cap, cfg["weak_trend_cap"])
        if cfg.get("strong_trend_cap") is not None and np.isfinite(rel5[i]):
            ma_gap = ma[cfg["fast"]][i] / ma[cfg["slow"]][i] - 1
            if rel5[i] >= cfg["strong_rel5_min"] and ma_gap >= cfg["strong_ma_gap_min"]:
                target_cap = max(target_cap, cfg["strong_trend_cap"])
        target_caps[i] = target_cap

        entry_volume_ok = True
        entry_volume_ok &= np.isfinite(vol_ratio[i]) and cfg["entry_vol_min"] <= vol_ratio[i] <= cfg["entry_vol_max"]
        entry_volume_ok &= day_pct[i] <= cfg["entry_max_day_pct"]
        if cfg["extra_entry_filter"] and i >= 10:
            entry_volume_ok &= np.isfinite(rel5[i]) and rel5[i] >= cfg["rel_min"]
            entry_volume_ok &= np.isfinite(low_gain[i]) and low_gain[i] >= cfg["low_gain_min"]
        entry_volume_ok &= ma[cfg["fast"]][i] >= ma[cfg["slow"]][i] * (1 + cfg["entry_cross_buffer"])

        if i == 0:
            armed = bool(trend_on[i])

        if not trend_on[i]:
            delta = -pos
            reason = "trend_exit" if pos > 0 else "hold"
            armed = True
            peak = np.nan
        else:
            if np.isfinite(reentry_trigger) and p[i] > reentry_trigger:
                armed = True
                reentry_trigger = np.nan
            peak = p[i] if not np.isfinite(peak) else max(peak, p[i])

            if pos > 0 and cfg["atr_stop"] is not None and np.isfinite(atr14[i]):
                stop = peak - cfg["atr_stop"] * atr14[i]
                if p[i] <= stop:
                    delta = -pos
                    reason = "atr_stop"
                    armed = False
                    reentry_trigger = peak

            if (
                delta == 0.0
                and pos > 0
                and np.isfinite(prior_high[i])
                and p[i] >= prior_high[i]
                and 0 <= day_pct[i] <= cfg["stall_max_gain"]
                and np.isfinite(vol_ratio[i])
                and vol_ratio[i] >= cfg["stall_vr_min"]
            ):
                delta = -pos
                reason = "high_volume_stall"

            if delta == 0.0 and armed and entry_volume_ok and entry_trend[i]:
                delta = target_cap - pos
                reason = "trend_entry"
                armed = False

            up_effective = max(cfg["up_thr"], cfg["up_atr_mult"] * atr_pct) if np.isfinite(atr_pct) else cfg["up_thr"]
            if delta == 0.0 and pos > 0 and day_pct[i] >= up_effective:
                sell_step = cfg["sell_step"]
                if (
                    cfg.get("vol_sell_ref") is not None
                    and np.isfinite(vol_ratio[i])
                    and vol_ratio[i] > cfg["vol_sell_ref"]
                ):
                    scale = (cfg["vol_sell_ref"] / vol_ratio[i]) ** cfg["vol_sell_power"]
                    sell_step = max(cfg["vol_sell_min"], cfg["sell_step"] * scale)
                delta = -min(pos, sell_step)
                reason = "up_sell"

            pullback_thr = cfg.get("pullback_add_threshold")
            if (
                delta == 0.0
                and pos > 0
                and pullback_thr is not None
                and day_pct[i] <= -pullback_thr
                and pos < target_cap
                and np.isfinite(vol_ratio[i])
                and vol_ratio[i] <= cfg.get("pullback_add_vol_max", np.inf)
            ):
                delta = min(target_cap - pos, cfg["pullback_add_step"])
                reason = "pullback_add"

            if delta == 0.0 and day_pct[i] <= -cfg["down_thr"] and pos < target_cap:
                delta = min(target_cap - pos, cfg["buy_step"])
                reason = "down_buy"

            # 风控只下修：波动率升高导致目标仓位下降时，超出上限一定带宽才减仓。
            if (
                delta == 0.0
                and pos > target_cap + cfg["cap_rebalance_band"]
                and cfg["cap_rebalance_band"] >= 0
            ):
                delta = target_cap - pos
                reason = "cap_down_rebalance"

        new_pos = min(cfg["cap"], max(0.0, pos + delta))
        if new_pos > 0 and pos <= 1e-12:
            peak = p[i]
        delta = new_pos - pos
        bought = max(delta, 0.0)
        sold = max(-delta, 0.0)

        if np.isfinite(prev[i]) and prev[i] > 0:
            if bought > 0 and p[i] >= prev[i] * 1.098:
                bought = 0.0
                if armed is False and pos <= 1e-12:
                    armed = True
            if sold > 0 and p[i] <= prev[i] * 0.902:
                sold = 0.0
            new_pos = pos + bought - sold
            delta = new_pos - pos

        kept = pos - sold
        if i == 0:
            day_ret = bought * (close[i] / p[i] - 1)
        elif np.isfinite(prev[i]) and prev[i] > 0:
            day_ret = (
                kept * (close[i] / prev[i] - 1)
                + bought * (close[i] / p[i] - 1)
                + sold * (p[i] / prev[i] - 1)
            )
        else:
            day_ret = 0.0
        day_ret -= abs(delta) * cfg["cost"]
        net[i] = day_ret
        pos = new_pos
        positions[i] = pos
        if abs(delta) > 1e-12:
            trades += 1
            if record:
                actions.append({
                    "date": str(data["date"].iloc[i].date()),
                    "reason": reason,
                    "position_after": round(pos, 6),
                    "delta": round(delta, 6),
                    "day_pct": round(float(day_pct[i]), 6),
                    "vol_ratio": None if not np.isfinite(vol_ratio[i]) else round(float(vol_ratio[i]), 4),
                    "target_cap": round(float(target_cap), 6),
                })
    return net, positions, target_caps, trades, actions, trend_on


def evaluate(data, gates, ma, cfg, masks):
    net, positions, caps, trades, actions, _ = run_v6(data, gates, ma, cfg, record=True)
    out = {"config": dict(cfg), "trades": trades, "actions": actions}
    for name, mask in masks.items():
        out[name] = compute_stats(net, data["date"], mask=mask, position=positions)
        positive = positions[mask & (positions > 1e-12)]
        out[name]["avg_position_when_invested"] = round(float(positive.mean()) if len(positive) else 0.0, 4)
        out[name]["max_position"] = round(float(positions[mask].max()), 4)
    return out, net, positions, caps


def summary(row):
    train = row["train"]
    validation = row["validation"]
    return {
        "name": row["config"]["name"],
        "cap_mode": row["config"]["cap_mode"],
        "cap": row["config"]["cap"],
        "floor": row["config"]["floor"],
        "vol_target": row["config"]["vol_target"],
        "sell_step": row["config"]["sell_step"],
        "cap_rebalance_band": row["config"]["cap_rebalance_band"],
        "trades": row["trades"],
        "train": train,
        "validation": validation,
        "holdout": row["holdout"],
        "full": row["full"],
        "avg_position_when_invested": {
            name: row[name].get("avg_position_when_invested") for name in ("train", "validation", "holdout", "full")
        },
        "selection_score": round(
            0.4 * (train["calmar"] or 0.0) + 0.6 * (validation["calmar"] or 0.0), 4
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default="2026-12-14")
    ap.add_argument("--minute-cache", default="/tmp/brjy_5m_qfq_2020.csv")
    ap.add_argument("--out", default="/tmp/brjy_position_management.json")
    args = ap.parse_args()

    data, _, ma = load_cached_inputs(start=args.start, end=args.end, minute_cache=args.minute_cache)
    data = enrich_v6(data, args.minute_cache)
    key = load_fuyao_key()
    sse = fetch_fuyao("/api/a-share-index/prices/historical", "000001.SH", args.start, args.end, key)
    gene = fetch_fuyao("/api/a-share-index/prices/historical", "885578.TI", args.start, args.end, key)
    gates = {
        "sse": gate_series(sse, 25, data["date"]),
        "gene": gate_series(gene, 60, data["date"]),
    }
    selected_gates = {
        "sse": gate_series(sse, SELECTED_GATE_MAS[0], data["date"]),
        "gene": gate_series(gene, SELECTED_GATE_MAS[1], data["date"]),
    }
    masks = {
        "train": (data["date"] <= pd.Timestamp("2023-12-31")).to_numpy(),
        "validation": ((data["date"] >= pd.Timestamp("2024-01-01")) & (data["date"] <= pd.Timestamp("2025-12-31"))).to_numpy(),
        "holdout": (data["date"] >= pd.Timestamp("2026-01-01")).to_numpy(),
        "full": np.ones(len(data), dtype=bool),
    }
    years = sorted(int(year) for year in data["date"].dt.year.unique())
    yearly_masks = {str(year): (data["date"].dt.year == year).to_numpy() for year in years}
    evaluation_masks = {**masks, **yearly_masks}

    configs = []
    for cap, sell_step in itertools.product((0.6, 0.7, 0.8, 0.9, 1.0), (0.25, 0.35)):
        configs.append(dict(
            V6_BASE, name=f"fixed_{cap:.2f}_{sell_step:.2f}", cap_mode="fixed", cap=cap,
            floor=cap, vol_target=None, sell_step=sell_step, cap_rebalance_band=9.0, cap_step=1.0,
        ))
    for cap, floor, vol_target, sell_step, band in itertools.product(
        (0.9, 1.0),
        (0.55, 0.6, 0.65, 0.7, 0.75),
        (0.45, 0.5, 0.55, 0.6, 0.65, 0.7),
        (0.3, 0.35, 0.4),
        (0.05, 0.10, 0.15),
    ):
        configs.append(dict(
            V6_BASE, name=f"vol_{cap:.2f}_{floor:.2f}_{vol_target:.2f}_{sell_step:.2f}_{band:.2f}",
            cap_mode="vol", cap=cap, floor=floor, vol_target=vol_target,
            sell_step=sell_step, cap_rebalance_band=band, cap_step=0.01,
        ))
    configs.append(dict(V6_BASE, **RECOMMENDED_DYNAMIC))
    configs.append(dict(V6_BASE, **OPTIMIZED_CANDIDATE))
    configs.append(dict(V6_BASE, **STRONG_TREND_CANDIDATE))
    configs.append(dict(V6_BASE, **RISK_BALANCED_CANDIDATE))

    rows = []
    recommended_row = None
    optimized_candidate_row = None
    strong_trend_candidate_row = None
    balanced_row = None
    recommended_positions = None
    recommended_caps = None
    strong_trend_positions = None
    strong_trend_caps = None
    selected_row = None
    selected_positions = None
    selected_caps = None
    balanced_positions = None
    balanced_caps = None
    for idx, cfg in enumerate(configs):
        row, net, positions, caps = evaluate(data, gates, ma, cfg, evaluation_masks)
        rows.append(row)
        if cfg["name"] == RECOMMENDED_DYNAMIC["name"]:
            recommended_row = row
            recommended_positions = positions
            recommended_caps = caps
        if cfg["name"] == OPTIMIZED_CANDIDATE["name"]:
            optimized_candidate_row = row
        if cfg["name"] == STRONG_TREND_CANDIDATE["name"]:
            strong_trend_candidate_row = row
            strong_trend_positions = positions
            strong_trend_caps = caps
        if cfg["name"] == RISK_BALANCED_CANDIDATE["name"]:
            balanced_row = row
            balanced_positions = positions
            balanced_caps = caps
        if idx == 0:
            print(f"baseline check: {cfg['name']} trades={row['trades']} full={row['full']['total_return']}", flush=True)

    selected_row, _, selected_positions, selected_caps = evaluate(
        data, selected_gates, ma, dict(V6_BASE, **SELECTED_CANDIDATE), evaluation_masks
    )
    rows.append(selected_row)

    base_name = "fixed_1.00_0.35"
    base = next(row for row in rows if row["config"]["name"] == base_name)
    expected = {"trades": 87, "train": 0.5477, "validation": 1.6949, "holdout": 0.2139, "full": 4.0629}
    actual = {
        "trades": base["trades"],
        "train": base["train"]["total_return"],
        "validation": base["validation"]["total_return"],
        "holdout": base["holdout"]["total_return"],
        "full": base["full"]["total_return"],
    }
    if actual != expected:
        raise RuntimeError(f"V6基线未对齐: expected={expected}, actual={actual}")

    eligible = [
        row for row in rows
        if row["train"]["max_drawdown"] >= -0.08 and row["validation"]["max_drawdown"] >= -0.08
    ]
    eligible.sort(
        key=lambda row: (
            0.4 * (row["train"]["calmar"] or 0.0) + 0.6 * (row["validation"]["calmar"] or 0.0),
            0.4 * row["train"]["annual_return"] + 0.6 * row["validation"]["annual_return"],
        ),
        reverse=True,
    )
    payload = {
        "window": [str(data["date"].iloc[0].date()), str(data["date"].iloc[-1].date())],
        "baseline_check": {"expected": expected, "actual": actual, "passed": True},
        "rows": [summary(row) for row in rows],
        "top20": [summary(row) for row in eligible[:20]],
        "recommended": summary(recommended_row),
        "optimized_candidate": summary(optimized_candidate_row),
        "strong_trend_candidate": summary(strong_trend_candidate_row),
        "risk_balanced_candidate": summary(balanced_row),
        "selected_candidate": {
            **summary(selected_row),
            "gate_ma": list(SELECTED_GATE_MAS),
            "selection_status": "selected_for_research_and_manual_execution",
            "production_daily_signal": False,
        },
        "yearly": {
            name: {
                year: row[year] for year in yearly_masks
            }
            for name, row in (
                ("recommended_v7", recommended_row),
                ("optimized_v8", optimized_candidate_row),
                ("strong_trend_v9", strong_trend_candidate_row),
                ("risk_balanced_v10", balanced_row),
                ("selected_v9_2_gene50", selected_row),
            )
        },
        "latest": {
            "date": str(data["date"].iloc[-1].date()),
            "position_pct": round(float(recommended_positions[-1]) * 100, 2),
            "risk_cap_pct": round(float(recommended_caps[-1]) * 100, 2),
            "strong_trend_position_pct": round(float(strong_trend_positions[-1]) * 100, 2),
            "strong_trend_risk_cap_pct": round(float(strong_trend_caps[-1]) * 100, 2),
            "selected_position_pct": round(float(selected_positions[-1]) * 100, 2),
            "selected_risk_cap_pct": round(float(selected_caps[-1]) * 100, 2),
            "selected_gate_ma": list(SELECTED_GATE_MAS),
            "risk_balanced_position_pct": round(float(balanced_positions[-1]) * 100, 2),
            "risk_balanced_risk_cap_pct": round(float(balanced_caps[-1]) * 100, 2),
        },
        "selection_note": "V9.2使用上证MA25+基因测序MA50；量比高于2时按平方根缩放减仓并设30%下限；收益优先，2026仅留出验收",
        "baseline_actions": next(row for row in rows if row["config"]["name"] == base_name)["actions"],
        "selection": "所有配置复用V6规则；训练2022-2023、验证2024-2025、留出2026仅验收",
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
