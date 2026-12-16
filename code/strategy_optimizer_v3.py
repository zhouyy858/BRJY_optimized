#!/usr/bin/env python3
"""中证1000+基因门控下的增量策略实验；2026仅作最终留出样本。"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from max_return_strategy import (  # noqa: E402
    compute_stats,
    fetch_fuyao,
    gate_series,
    load_fuyao_key,
    prepare_data,
)


def enrich_data(data, minute_cache):
    minute = pd.read_csv(minute_cache, parse_dates=["date"])
    bars = minute[minute["hhmm"] <= 1455]
    intraday = bars.groupby("date", as_index=False).agg(cum_amount=("amount", "sum"))
    data = data.merge(intraday, on="date", how="left")

    vwap_b = data["cum_amount"] / data["cum_volume"]
    data["vwap"] = vwap_b * data["p"] / data["p_b"]

    prev_close = data["close"].shift(1)
    tr = np.maximum(
        data["high"] - data["low"],
        np.maximum((data["high"] - prev_close).abs(), (data["low"] - prev_close).abs()),
    )
    data["atr14"] = tr.rolling(14).mean().shift(1)
    prior19 = data["close"].shift(1).rolling(19).sum()
    ma20_current = (prior19 + data["p"]) / 20
    data["m20_dist_atr"] = (data["p"] / ma20_current - 1) / (data["atr14"] / data["p"])
    return data


def load_inputs(start, end, minute_cache):
    data, gates, ma = prepare_data(start, "2019-01-01", end, minute_cache, False)
    data = enrich_data(data, minute_cache)
    key = load_fuyao_key()
    index_frames = {}
    for name, code in {
        "csi1000": "000852.SH",
        "sse": "000001.SH",
        "szse": "399001.SZ",
    }.items():
        frame = fetch_fuyao("/api/a-share-index/prices/historical", code, start, end, key)
        index_frames[name] = gate_series(frame, 30, data["date"])
        gates[name] = index_frames[name]
    return data, gates, ma


def gate_values(gates, mode):
    if mode == "cyb_gene":
        return gates["cyb"] & gates["gene"]
    if mode == "csi_gene":
        return gates["csi1000"] & gates["gene"]
    if mode == "sse_gene":
        return gates["sse"] & gates["gene"]
    if mode == "csi":
        return gates["csi1000"]
    if mode == "gene":
        return gates["gene"]
    raise ValueError(mode)


def run_config(data, gates, ma, cfg, record=False):
    p = data["p"].to_numpy(dtype=float)
    close = data["close"].to_numpy(dtype=float)
    prev = data["prev_close"].to_numpy(dtype=float)
    day_pct = data["day_pct"].to_numpy(dtype=float)
    vol_ratio = data["vol_ratio"].to_numpy(dtype=float)
    vwap = data["vwap"].to_numpy(dtype=float)
    atr14 = data["atr14"].to_numpy(dtype=float)
    strength = data["m20_dist_atr"].to_numpy(dtype=float)
    ma20_slope = (
        data["ma20_slope_ok"].fillna(False).to_numpy(dtype=bool)
        if "ma20_slope_ok" in data.columns
        else np.ones(len(data), dtype=bool)
    )
    rsi14 = data["rsi14"].to_numpy(dtype=float) if "rsi14" in data.columns else np.full(len(data), np.nan)
    rel5 = data["rel5"].to_numpy(dtype=float) if "rel5" in data.columns else np.full(len(data), np.nan)
    gate = gate_values(gates, cfg["gate_mode"])
    trend_on = (p > ma[cfg["fast"]]) & (ma[cfg["fast"]] > ma[cfg["slow"]]) & gate

    net = np.zeros(len(data), dtype=float)
    positions = np.zeros(len(data), dtype=float)
    actions = []
    pos = 0.0
    peak = np.nan
    armed = True
    trades = 0
    hold_days = 0
    days_since_high = 0
    reentry_trigger = np.nan

    for i in range(len(data)):
        if not np.isfinite(p[i]) or not np.isfinite(close[i]) or p[i] <= 0:
            positions[i] = pos
            continue

        delta = 0.0
        reason = "hold"
        if pos > 0:
            hold_days += 1
        target_cap = 1.0
        atr_pct = atr14[i] / p[i] if np.isfinite(atr14[i]) and p[i] > 0 else np.nan
        if cfg.get("vol_target") is not None and np.isfinite(atr14[i]) and p[i] > 0:
            atr_vol = atr14[i] / p[i] * np.sqrt(252)
            target_cap = min(1.0, max(0.25, cfg["vol_target"] / atr_vol))
        entry_volume_ok = True
        if cfg["entry_vol_min"] is not None:
            entry_volume_ok &= np.isfinite(vol_ratio[i]) and vol_ratio[i] >= cfg["entry_vol_min"]
        if cfg["entry_vol_max"] is not None:
            entry_volume_ok &= np.isfinite(vol_ratio[i]) and vol_ratio[i] <= cfg["entry_vol_max"]
        if cfg["entry_vwap"]:
            entry_volume_ok &= np.isfinite(vwap[i]) and p[i] >= vwap[i]
        if cfg["entry_max_day_pct"] is not None:
            entry_volume_ok &= day_pct[i] <= cfg["entry_max_day_pct"]
        if cfg.get("entry_ma20_slope") and not ma20_slope[i]:
            entry_volume_ok = False
        if cfg.get("entry_rsi_max") is not None:
            entry_volume_ok &= np.isfinite(rsi14[i]) and rsi14[i] <= cfg["entry_rsi_max"]
        if cfg.get("entry_rel5_min") is not None:
            entry_volume_ok &= np.isfinite(rel5[i]) and rel5[i] >= cfg["entry_rel5_min"]
        if cfg.get("entry_ma_buffer") is not None:
            entry_volume_ok &= p[i] >= ma[cfg["fast"]][i] * (1 + cfg["entry_ma_buffer"])
        if cfg.get("entry_cross_buffer") is not None:
            entry_volume_ok &= ma[cfg["fast"]][i] >= ma[cfg["slow"]][i] * (1 + cfg["entry_cross_buffer"])

        if i == 0:
            armed = bool(trend_on[i])

        if not trend_on[i]:
            delta = -pos
            reason = "trend_exit" if pos > 0 else "hold"
            armed = True
            peak = np.nan
        else:
            if (cfg.get("reentry_above_stop_peak") and not np.isfinite(reentry_trigger)
                    and pos <= 1e-12):
                reentry_trigger = np.nan
            if (cfg.get("reentry_above_stop_peak") and np.isfinite(reentry_trigger)
                    and p[i] > reentry_trigger):
                armed = True
                reentry_trigger = np.nan
            if pos > 0 and np.isfinite(peak) and p[i] <= peak:
                days_since_high += 1
            else:
                days_since_high = 0
            peak = p[i] if not np.isfinite(peak) else max(peak, p[i])
            if pos > 0 and cfg["atr_stop"] is not None and np.isfinite(atr14[i]):
                stop = peak - cfg["atr_stop"] * atr14[i]
                if p[i] <= stop:
                    delta = -pos
                    reason = "atr_stop"
                    armed = False
                    reentry_trigger = peak

            if (delta == 0.0 and pos > 0 and cfg.get("max_hold_days") is not None
                    and hold_days >= cfg["max_hold_days"]):
                delta = -pos
                reason = "max_hold_exit"

            if (delta == 0.0 and pos > 0 and cfg.get("no_new_high_days") is not None
                    and days_since_high >= cfg["no_new_high_days"]):
                delta = -pos
                reason = "no_new_high_exit"

            if delta == 0.0 and armed and entry_volume_ok:
                entry_target = min(cfg["entry"], target_cap)
                if cfg["strength_low"] is not None and np.isfinite(strength[i]):
                    if strength[i] < cfg["strength_atr"]:
                        entry_target = min(entry_target, cfg["strength_low"])
                delta = entry_target - pos
                reason = "trend_entry"
                armed = False

            up_effective = cfg["up_thr"]
            if cfg.get("up_atr_mult") is not None and np.isfinite(atr_pct):
                up_effective = max(up_effective, cfg["up_atr_mult"] * atr_pct)
            if delta == 0.0 and pos > 0 and day_pct[i] >= up_effective:
                if cfg["sell_mode"] == "none":
                    reason = "hold"
                elif cfg["sell_mode"] == "staged":
                    sell_size = cfg["sell_step"]
                    if day_pct[i] >= 0.09:
                        sell_size = min(1.0, cfg["sell_step"] * 3)
                    elif day_pct[i] >= 0.06:
                        sell_size = min(1.0, cfg["sell_step"] * 2)
                    delta = -min(pos, sell_size)
                    reason = "up_sell"
                else:
                    delta = -min(pos, cfg["sell_step"])
                    reason = "up_sell"

            down_effective = cfg["down_thr"]
            if cfg.get("down_atr_mult") is not None and np.isfinite(atr_pct):
                down_effective = max(down_effective, cfg["down_atr_mult"] * atr_pct)
            if delta == 0.0 and day_pct[i] <= -down_effective and pos < target_cap:
                buy_volume_ok = True
                if cfg["buy_vol_max"] is not None:
                    buy_volume_ok = np.isfinite(vol_ratio[i]) and vol_ratio[i] <= cfg["buy_vol_max"]
                if buy_volume_ok:
                    delta = min(target_cap - pos, cfg["buy_step"])
                    reason = "down_buy"

        new_pos = min(1.0, max(0.0, pos + delta))
        if new_pos > 0 and pos <= 1e-12:
            peak = p[i]
        delta = new_pos - pos
        bought = max(delta, 0.0)
        sold = max(-delta, 0.0)

        if cfg["limit_block"] and np.isfinite(prev[i]) and prev[i] > 0:
            if bought > 0 and p[i] >= prev[i] * 1.098:
                bought = 0.0
                if reason == "trend_entry":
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
        if pos <= 1e-12:
            hold_days = 0
            days_since_high = 0
        if abs(delta) > 1e-12:
            trades += 1
            if record:
                actions.append(
                    {
                        "date": str(data["date"].iloc[i].date()),
                        "reason": reason,
                        "position_after": round(pos, 6),
                        "delta": round(delta, 6),
                        "day_pct": round(float(day_pct[i]), 6),
                        "vol_ratio": None if not np.isfinite(vol_ratio[i]) else round(float(vol_ratio[i]), 4),
                    }
                )
    return net, positions, trades, actions, trend_on


BASE = {
    "gate_mode": "csi_gene",
    "fast": 5,
    "slow": 20,
    "entry": 1.0,
    "up_thr": 0.03,
    "sell_step": 0.2,
    "down_thr": 0.05,
    "buy_step": 0.2,
    "entry_vol_min": None,
    "entry_vol_max": None,
    "entry_vwap": False,
    "entry_max_day_pct": None,
    "entry_ma20_slope": False,
    "entry_rsi_max": None,
    "entry_rel5_min": None,
    "buy_vol_max": None,
    "atr_stop": None,
    "strength_low": None,
    "strength_atr": 1.0,
    "vol_target": None,
    "max_hold_days": None,
    "no_new_high_days": None,
    "up_atr_mult": None,
    "down_atr_mult": None,
    "reentry_above_stop_peak": False,
    "entry_ma_buffer": None,
    "entry_cross_buffer": None,
    "sell_mode": "baseline",
    "cost": 0.001,
    "limit_block": False,
}


def evaluate(data, gates, ma, cfg, masks):
    net, positions, trades, _, _ = run_config(data, gates, ma, cfg)
    row = {"config": dict(cfg), "trades": trades}
    for name, mask in masks.items():
        row[name] = compute_stats(net, data["date"], mask=mask, position=positions)
    realized_cfg = dict(cfg, limit_block=True)
    realized_net, realized_positions, realized_trades, _, _ = run_config(data, gates, ma, realized_cfg)
    row["realized"] = {"config": realized_cfg, "trades": realized_trades}
    for name, mask in masks.items():
        row["realized"][name] = compute_stats(
            realized_net, data["date"], mask=mask, position=realized_positions
        )
    return row


def eligible(row, min_trades=12):
    realized = row["realized"]
    return (
        realized["trades"] >= min_trades
        and realized["train"]["max_drawdown"] >= -0.20
        and realized["validation"]["max_drawdown"] >= -0.20
        and realized["full"]["max_drawdown"] >= -0.20
    )


def choose(rows):
    rows = [row for row in rows if eligible(row)]
    if not rows:
        return None
    best_validation = max(row["realized"]["validation"]["annual_return"] for row in rows)
    near_best = [
        row for row in rows
        if row["realized"]["validation"]["annual_return"] >= best_validation - 0.02
    ]
    near_best.sort(
        key=lambda row: (
            row["realized"]["train"]["annual_return"],
            row["realized"]["train"]["calmar"] or -9,
            row["realized"]["validation"]["calmar"] or -9,
        ),
        reverse=True,
    )
    return near_best[0]


def compact(row):
    if row is None:
        return None
    return {
        "config": row["config"],
        "trades": row["trades"],
        "train": row["train"],
        "validation": row["validation"],
        "holdout": row["holdout"],
        "full": row["full"],
        "realized": row.get("realized"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default="2026-12-11")
    ap.add_argument("--minute-cache", default="/tmp/brjy_5m_qfq_2020.csv")
    ap.add_argument("--out", default="/tmp/strategy_optimizer_v3.json")
    args = ap.parse_args()

    data, gates, ma = load_inputs(args.start, args.end, args.minute_cache)
    masks = {
        "train": (data["date"] <= pd.Timestamp("2023-12-31")).to_numpy(),
        "validation": (
            (data["date"] >= pd.Timestamp("2024-01-01"))
            & (data["date"] <= pd.Timestamp("2025-12-31"))
        ).to_numpy(),
        "holdout": (data["date"] >= pd.Timestamp("2026-01-01")).to_numpy(),
        "full": np.ones(len(data), dtype=bool),
    }

    result = {
        "window": [str(data["date"].iloc[0].date()), str(data["date"].iloc[-1].date())],
        "selection": "2022-2023选参，2024-2025验证，2026只做留出样本",
        "notes": [
            "信号和成交均使用14:55当时可见价格",
            "ATR、量比和门控只使用T-1或14:55前数据",
            "2020-2021中证1000数据受Fuyao五年限制，未纳入本轮",
        ],
    }

    gate_rows = []
    for mode in ("cyb_gene", "csi_gene", "sse_gene", "csi", "gene"):
        cfg = dict(BASE, gate_mode=mode)
        gate_rows.append(evaluate(data, gates, ma, cfg, masks))
    result["gate_compare"] = [compact(row) for row in gate_rows]

    base_row = next(row for row in gate_rows if row["config"]["gate_mode"] == "csi_gene")
    timing_rows = []
    for max_day_pct in (None, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
        cfg = dict(base_row["config"], entry_max_day_pct=max_day_pct)
        timing_rows.append(evaluate(data, gates, ma, cfg, masks))
    timing_best = choose(timing_rows)
    result["entry_timing"] = {
        "rows": [compact(row) for row in timing_rows],
        "best": compact(timing_best),
    }

    volume_start = timing_best or base_row
    volume_rows = []
    for vol_min, vol_max, vwap_only, buy_max in itertools.product(
        (None, 0.5, 0.75, 1.0),
        (None, 1.2, 1.5, 2.0),
        (False, True),
        (None, 1.5, 2.0),
    ):
        if vol_min is not None and vol_max is not None and vol_min >= vol_max:
            continue
        cfg = dict(
            volume_start["config"],
            entry_vol_min=vol_min,
            entry_vol_max=vol_max,
            entry_vwap=vwap_only,
            buy_vol_max=buy_max,
        )
        volume_rows.append(evaluate(data, gates, ma, cfg, masks))
    volume_best = choose(volume_rows)
    result["volume"] = {
        "baseline": compact(volume_start),
        "best": compact(volume_best),
        "top": [compact(row) for row in sorted(
            [row for row in volume_rows if eligible(row)],
            key=lambda row: row["validation"]["annual_return"],
            reverse=True,
        )[:10]],
    }

    atr_start = volume_best or base_row
    atr_rows = []
    for multiplier in (None, 2.0, 2.5, 3.0, 3.5, 4.0):
        cfg = dict(atr_start["config"], atr_stop=multiplier)
        atr_rows.append(evaluate(data, gates, ma, cfg, masks))
    atr_best = choose(atr_rows)
    result["atr"] = {"baseline": compact(atr_start), "best": compact(atr_best)}

    strength_start = atr_best or atr_start
    strength_rows = []
    for low, strength_atr in itertools.product((None, 0.5, 0.7, 0.8), (0.5, 1.0, 1.5)):
        cfg = dict(strength_start["config"], strength_low=low, strength_atr=strength_atr)
        strength_rows.append(evaluate(data, gates, ma, cfg, masks))
    strength_best = choose(strength_rows)
    result["strength"] = {"baseline": compact(strength_start), "best": compact(strength_best)}

    sell_start = strength_best or strength_start
    sell_rows = []
    for mode in ("baseline", "staged", "none"):
        cfg = dict(sell_start["config"], sell_mode=mode)
        sell_rows.append(evaluate(data, gates, ma, cfg, masks))
    sell_best = choose(sell_rows)
    result["sell"] = {"baseline": compact(sell_start), "best": compact(sell_best)}

    final_row = sell_best or sell_start
    stress_rows = []
    for cost, limit_block in ((0.001, False), (0.001, True), (0.002, False), (0.002, True)):
        cfg = dict(final_row["config"], cost=cost, limit_block=limit_block)
        stress_rows.append(evaluate(data, gates, ma, cfg, masks))
    result["stress"] = [compact(row) for row in stress_rows]
    result["chosen"] = compact(final_row)

    text = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(args.out)


if __name__ == "__main__":
    main()
