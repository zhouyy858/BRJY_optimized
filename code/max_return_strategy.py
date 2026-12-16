#!/usr/bin/env python3
"""收益优先、回撤约束下的14:55交易策略训练与留出样本验证。"""
import argparse
import datetime as dt
import itertools
import json
import os
import time
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd
import requests


FUYAO_BASE = "https://fuyao.aicubes.cn"
FUYAO_KEY_FILE = Path.home() / "Library/Application Support/hithink-finance/credentials.env"


def load_fuyao_key():
    for line in FUYAO_KEY_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("HITHINK_FINANCE_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("未找到 HITHINK_FINANCE_API_KEY")


def _epoch_ms(date_text):
    return int(dt.datetime.fromisoformat(date_text).timestamp() * 1000)


def _fetch_fuyao_window(path, thscode, start, end, key, adjust=None):
    params = {"thscode": thscode, "interval": "1d", "start": _epoch_ms(start), "end": _epoch_ms(end)}
    if adjust:
        params["adjust"] = adjust
    last_err = None
    for attempt in range(3):
        try:
            response = requests.get(
                FUYAO_BASE + path, params=params,
                headers={"X-API-Key": key}, timeout=30)
            payload = response.json()
            if payload.get("code") == 0 and payload.get("data", {}).get("item"):
                rows = payload["data"]["item"]
                df = pd.DataFrame(rows)
                df["date"] = pd.to_datetime(df["date_ms"], unit="ms").dt.tz_localize("UTC").dt.tz_convert(
                    "Asia/Shanghai").dt.tz_localize(None).dt.normalize()
                rename = {
                    "open_price": "open", "high_price": "high", "low_price": "low",
                    "close_price": "close", "turnover": "amount",
                }
                df = df.rename(columns=rename)
                keep = [c for c in ["date", "open", "high", "low", "close", "volume", "amount"] if c in df.columns]
                return df[keep].sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
            last_err = payload
        except Exception as exc:
            last_err = str(exc)
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Fuyao 获取失败 {thscode}: {last_err}")


def fetch_fuyao(path, thscode, start, end, key, adjust=None):
    start_dt = dt.datetime.fromisoformat(start)
    end_dt = dt.datetime.fromisoformat(end)
    frames = []
    cursor = start_dt
    while cursor <= end_dt:
        chunk_end = min(end_dt, cursor + dt.timedelta(days=365 * 4))
        frames.append(_fetch_fuyao_window(
            path, thscode, cursor.date().isoformat(), chunk_end.date().isoformat(), key, adjust))
        cursor = chunk_end + dt.timedelta(days=1)
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def _rows(rs):
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    return rows


def fetch_baostock(code, fields, start, end, frequency):
    for attempt in range(3):
        rs = bs.query_history_k_data_plus(
            code, fields, start_date=start, end_date=end,
            frequency=frequency, adjustflag="2")
        if rs.error_code == "0":
            rows = _rows(rs)
            if rows:
                return rows
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Baostock {frequency} 数据获取失败: {code}")


def load_minute(code, start, end, cache, refresh):
    if cache and os.path.exists(cache) and not refresh:
        df = pd.read_csv(cache, parse_dates=["date"])
    else:
        fields = "date,time,open,high,low,close,volume,amount"
        cols = fields.split(",")
        df = pd.DataFrame(fetch_baostock(code, fields, start, end, "5"), columns=cols)
        for col in cols[2:]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["date"] = pd.to_datetime(df["date"])
        df["hhmm"] = df["time"].astype(str).str[8:12].astype(int)
        df = df.sort_values(["date", "hhmm"]).drop_duplicates(["date", "hhmm"], keep="last").reset_index(drop=True)
        if cache:
            os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
            df.to_csv(cache, index=False)
    if "hhmm" not in df.columns:
        df["hhmm"] = df["time"].astype(str).str[8:12].astype(int)
    return df.sort_values(["date", "hhmm"]).reset_index(drop=True)


def load_baostock_daily(code, start, end):
    fields = "date,open,high,low,close,volume,amount"
    cols = fields.split(",")
    df = pd.DataFrame(fetch_baostock(code, fields, start, end, "d"), columns=cols)
    for col in cols[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def compute_stats(net, dates, mask=None, position=None):
    net = pd.Series(np.asarray(net, dtype=float), index=pd.to_datetime(dates))
    if mask is not None:
        net = net[mask]
    net = net.dropna()
    if net.empty:
        return None
    equity = (1 + net).cumprod() - 1
    total = float(equity.iloc[-1])
    ann = (1 + total) ** (252.0 / len(net)) - 1 if total > -1 else -1.0
    growth = 1 + equity
    drawdown = growth / growth.cummax() - 1
    mdd = float(drawdown.min())
    out = {
        "total_return": round(total, 4),
        "annual_return": round(ann, 4),
        "max_drawdown": round(mdd, 4),
        "current_drawdown": round(float(drawdown.iloc[-1]), 4),
        "annual_vol": round(float(net.std(ddof=0) * np.sqrt(252)), 4),
        "calmar": round(ann / abs(mdd), 3) if mdd < 0 else None,
        "days": len(net),
    }
    if position is not None:
        out["final_position"] = round(float(pd.Series(position, index=pd.to_datetime(dates))[mask].iloc[-1]), 4) if mask is not None else round(float(position[-1]), 4)
    return out


def gate_series(df, ma, dates):
    close = df.set_index("date")["close"]
    flag = (close > close.rolling(ma).mean()).shift(1)
    return flag.reindex(dates).fillna(False).to_numpy(dtype=bool)


def prepare_data(eval_start, data_start, end, minute_cache, refresh):
    key = load_fuyao_key()
    stock = fetch_fuyao("/api/a-share/prices/historical", "000710.SZ", data_start, end, key, "forward")
    med = fetch_fuyao("/api/fund/market/historical", "512010.SH", "2023-01-01", end, key, "forward")
    cyb = fetch_fuyao("/api/a-share-index/prices/historical", "399006.SZ", "2022-01-01", end, key)
    gene = fetch_fuyao("/api/a-share-index/prices/historical", "885578.TI", "2022-01-01", end, key)
    repo_data = Path(__file__).resolve().parent.parent / "data"
    for filename, remote_name in (
        ("sh512010_daily.csv", "med"),
        ("sz399006_daily.csv", "cyb"),
        ("ths_gene_sequencing_daily.csv", "gene"),
    ):
        local_path = repo_data / filename
        if not local_path.exists():
            continue
        local = pd.read_csv(local_path, encoding="utf-8-sig", parse_dates=["date"])
        remote = {"med": med, "cyb": cyb, "gene": gene}[remote_name]
        merged = pd.concat([local, remote], ignore_index=True, sort=False)
        merged = merged.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        if filename == "sh512010_daily.csv":
            med = merged
        elif filename == "sz399006_daily.csv":
            cyb = merged
        else:
            gene = merged

    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"Baostock 登录失败: {login.error_code} {login.error_msg}")
    try:
        minute = load_minute("sz.000710", eval_start, end, minute_cache or None, refresh)
        bs_daily = load_baostock_daily("sz.000710", eval_start, end)
    finally:
        bs.logout()

    bars = minute[minute["hhmm"] <= 1455]
    intraday = bars.groupby("date", as_index=False).agg(
        p_b=("close", "last"), cum_volume=("volume", "sum"))
    close_b = minute[minute["hhmm"] == 1500].groupby("date", as_index=False).agg(close_b=("close", "last"))
    intraday = intraday.merge(close_b, on="date", how="left").merge(
        bs_daily[["date", "close"]].rename(columns={"close": "baostock_close"}), on="date", how="left")

    data = stock.merge(intraday, on="date", how="inner").sort_values("date").reset_index(drop=True)
    scale = data["baostock_close"] / data["close"]
    data["p"] = data["p_b"] / scale
    data["prev_close"] = data["close"].shift(1)
    data["day_pct"] = data["p"] / data["prev_close"] - 1
    data["vol_ratio"] = data["cum_volume"] / data["volume"].shift(1).rolling(20).mean()

    dates = data["date"]
    gates = {
        "med": gate_series(med, 20, dates),
        "cyb": gate_series(cyb, 30, dates),
        "gene": gate_series(gene, 30, dates),
    }
    ma = {}
    for n in (3, 5, 10, 14, 20, 30, 60):
        prior_sum = data["close"].shift(1).rolling(n - 1).sum()
        ma[n] = ((prior_sum + data["p"]) / n).to_numpy(dtype=float)
    data = data[data["date"] >= pd.Timestamp(eval_start)].reset_index(drop=True)
    for col in ("p", "prev_close", "day_pct", "vol_ratio"):
        data[col] = data[col].astype(float)
    gates = {name: values[data.index + (len(values) - len(data))] for name, values in gates.items()}
    ma = {n: values[-len(data):] for n, values in ma.items()}
    return data, gates, ma


def gate_mask(gates, mask):
    result = np.ones(len(gates["med"]), dtype=bool)
    if mask & 1:
        result &= gates["med"]
    if mask & 2:
        result &= gates["cyb"]
    if mask & 4:
        result &= gates["gene"]
    return result


def run_config(data, gates, ma, cfg, record=False):
    p = data["p"].to_numpy(dtype=float)
    close = data["close"].to_numpy(dtype=float)
    prev = data["prev_close"].to_numpy(dtype=float)
    day_pct = data["day_pct"].to_numpy(dtype=float)
    vol_ratio = data["vol_ratio"].to_numpy(dtype=float)
    trend_on = (p > ma[cfg["fast"]]) & (ma[cfg["fast"]] > ma[cfg["slow"]]) & gate_mask(gates, cfg["gates"])

    net = np.zeros(len(data), dtype=float)
    positions = np.zeros(len(data), dtype=float)
    actions = []
    pos = 0.0
    prev_on = False
    trades = 0

    for i in range(len(data)):
        if not np.isfinite(p[i]) or not np.isfinite(close[i]) or p[i] <= 0:
            positions[i] = pos
            continue
        delta = 0.0
        reason = "hold"
        if i == 0:
            target = cfg["entry"] if trend_on[i] else cfg["bear_cap"]
            delta = target - pos
            reason = "initial"
        elif not trend_on[i]:
            target = min(pos, cfg["bear_cap"])
            delta = target - pos
            reason = "trend_exit"
        else:
            if not prev_on and pos < cfg["entry"]:
                delta = cfg["entry"] - pos
                reason = "trend_entry"
            elif day_pct[i] >= cfg["up_thr"]:
                delta = -min(pos, cfg["sell_step"])
                reason = "up_sell"
            elif day_pct[i] <= -cfg["down_thr"]:
                volume_ok = cfg["vol_max"] is None or (np.isfinite(vol_ratio[i]) and vol_ratio[i] <= cfg["vol_max"])
                if volume_ok and pos < 1.0:
                    delta = min(1.0 - pos, cfg["buy_step"])
                    reason = "down_buy"

        new_pos = min(1.0, max(0.0, pos + delta))
        delta = new_pos - pos
        bought = max(delta, 0.0)
        sold = max(-delta, 0.0)
        kept = pos - sold
        if i == 0:
            day_ret = bought * (close[i] / p[i] - 1)
        elif np.isfinite(prev[i]) and prev[i] > 0:
            day_ret = (kept * (close[i] / prev[i] - 1)
                       + bought * (close[i] / p[i] - 1)
                       + sold * (p[i] / prev[i] - 1))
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
                    "date": str(data["date"].iloc[i].date()), "reason": reason,
                    "position_after": round(pos, 6), "delta": round(delta, 6),
                    "day_pct": None if not np.isfinite(day_pct[i]) else round(float(day_pct[i]), 6),
                })
        prev_on = bool(trend_on[i])
    return net, positions, trades, actions, trend_on


def cfg_key(cfg):
    return tuple(sorted(cfg.items()))


def row_for(cfg, data, net, positions, trades, masks):
    out = {"config": {k: v for k, v in cfg.items() if k != "cost"}, "trades": trades}
    for name, mask in masks.items():
        out[name] = compute_stats(net, data["date"], mask=mask, position=positions)
    return out


def main():
    ap = argparse.ArgumentParser(description="20%最大回撤约束下的收益优先策略训练")
    ap.add_argument("--start", default="2020-01-02")
    ap.add_argument("--data-start", default="2019-01-01")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    ap.add_argument("--train-end", default="2023-12-31")
    ap.add_argument("--valid-start", default="2024-01-01")
    ap.add_argument("--valid-end", default="2025-12-31")
    ap.add_argument("--holdout-start", default="2026-01-01")
    ap.add_argument("--min-trades", type=int, default=12)
    ap.add_argument("--cost", type=float, default=0.001)
    ap.add_argument("--minute-cache", default="")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()

    data, gates, ma = prepare_data(args.start, args.data_start, args.end, args.minute_cache, args.refresh)
    masks = {
        "train": (data["date"] <= pd.Timestamp(args.train_end)).to_numpy(),
        "validation": ((data["date"] >= pd.Timestamp(args.valid_start)) & (data["date"] <= pd.Timestamp(args.valid_end))).to_numpy(),
        "holdout": (data["date"] >= pd.Timestamp(args.holdout_start)).to_numpy(),
        "full": np.ones(len(data), dtype=bool),
    }
    grid = itertools.product(
        (3, 5, 10, 20), (20, 30, 60), range(8),
        (0.0, 0.1), (0.75, 1.0),
        (0.03, 0.05, 0.07), (0.1, 0.2), (0.03, 0.05, 0.07), (0.1, 0.2), (None, 1.5))
    evaluated = []
    for fast, slow, gates_mask, bear_cap, entry, up_thr, sell_step, down_thr, buy_step, vol_max in grid:
        if fast >= slow:
            continue
        cfg = {
            "fast": fast, "slow": slow, "gates": gates_mask,
            "bear_cap": bear_cap, "entry": entry, "up_thr": up_thr, "sell_step": sell_step,
            "down_thr": down_thr, "buy_step": buy_step, "vol_max": vol_max, "cost": args.cost,
        }
        net, positions, trades, _, _ = run_config(data, gates, ma, cfg)
        row = row_for(cfg, data, net, positions, trades, masks)
        if (row["train"] and row["train"]["max_drawdown"] >= -0.20
                and row["validation"] and row["validation"]["max_drawdown"] >= -0.20
                and trades >= args.min_trades):
            evaluated.append(row)

    valid_ok = evaluated
    valid_ok.sort(key=lambda r: (r["validation"]["annual_return"], r["validation"]["calmar"], r["validation"]["total_return"]), reverse=True)
    if valid_ok:
        best_validation = valid_ok[0]["validation"]["annual_return"]
        near_best = [r for r in valid_ok if r["validation"]["annual_return"] >= best_validation - 0.01]
        near_best.sort(key=lambda r: (
            r["train"]["annual_return"], r["train"]["calmar"], r["validation"]["calmar"]), reverse=True)
        chosen_row = near_best[0]
    else:
        chosen_row = max(evaluated, key=lambda r: r["validation"]["annual_return"] if r["validation"] else -9)
    chosen_cfg = dict(chosen_row["config"])
    chosen_cfg["cost"] = args.cost
    net, positions, trades, actions, trend_on = run_config(data, gates, ma, chosen_cfg, record=True)

    latest = {
        "date": str(data["date"].iloc[-1].date()),
        "decision_price": round(float(data["p"].iloc[-1]), 4),
        "prev_close": round(float(data["prev_close"].iloc[-1]), 4),
        "intraday_pct": round(float(data["day_pct"].iloc[-1]), 6),
        "volume_ratio_before_1455": None if not np.isfinite(data["vol_ratio"].iloc[-1]) else round(float(data["vol_ratio"].iloc[-1]), 4),
        "trend_on": bool(trend_on[-1]),
        "position": round(float(positions[-1]), 4),
    }
    result = {
        "window": [str(data["date"].iloc[0].date()), str(data["date"].iloc[-1].date())],
        "selection": {
            "train": f"2020-01-02~2023-12-31，最大回撤不超过20%，至少{args.min_trades}笔交易",
            "validation": "2024-2025年化收益相差1个百分点内时，优先训练期收益与Calmar；最大回撤不超过20%",
            "holdout": "2026年只做最终验证，不参与选参",
        },
        "chosen": chosen_cfg,
        "performance": {
            "train": chosen_row["train"], "validation": chosen_row["validation"],
            "holdout": chosen_row["holdout"], "full": chosen_row["full"],
            "trades": trades,
        },
        "latest": latest,
        "top_train": sorted(evaluated, key=lambda r: (r["train"]["annual_return"], r["train"]["calmar"]), reverse=True)[:10],
        "validation_top10": valid_ok[:10],
        "actions": actions,
        "data": {
            "daily": "Fuyao个股/ETF/指数日线，forward复权",
            "intraday": "Baostock 5分钟线，只取14:55价格和累计成交量，并映射到Fuyao复权价",
            "gates": "医药ETF>MA20、创业板>MA30、基因测序>MA30，均使用T-1收盘",
        },
        "notes": [
            "信号与成交均使用14:55同一时点价格，不使用当日收盘价做决策",
            "未模拟涨跌停无法成交、滑点和停牌；参数选择仍有数据窥探风险",
            "历史表现不代表未来，不构成投资建议",
        ],
    }
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=str)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
