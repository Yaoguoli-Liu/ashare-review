"""独立复算：不用 sector_factor_scan.py 的任何函数，从原始面板 + 前瞻收益重算
非重叠 h 日持有的毛收益、换手、成本、净收益与 t 值，逐行对账 scan_results.csv。

存在的意义：协作者核验第 2 步要求"独立核对非重叠收益/换手/成本的数学关系"。
如果复算脚本 import 被测模块，那只是自证；这里只依赖 parquet 原始数据和写死的常量，
把所有口径在脚本里重新实现一遍。

用法：
    & .venv\\Scripts\\python.exe tools\\verify_nonoverlap_independent.py --data reports\\sector_scan_20261229

校验项：
  n_periods / ls_mean / ls_net / t_gross / t_net / win_rate / turnover_period / cost_per_period
恒等式：
  ls_mean - ls_net == cost_per_period（逐行）
  turnover_annual == turnover_period * 244 / h
  ls_net_annual == ls_net * 244 / h
返回码：全对 0；有偏差 1；输入缺失 2。
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT = pd.Timestamp("2025-07-01")
COST_BPS_PER_SIDE = 10.0
N_QUANTILES = 5
TRADING_DAYS = 244
TIE_SEED = 20261230
TOL = 1e-9           # 相对容差（t 值、均值都应逐位相同，这里留浮点余量）


def my_bins(df: pd.DataFrame) -> pd.DataFrame:
    """分档：整行按值排序，同值用固定种子随机键破并列，再切成 5 等份。"""
    n_row, n_col = df.shape
    keys = np.random.default_rng(TIE_SEED).random((n_row, n_col))
    vals = df.to_numpy(dtype="float64")
    out = np.full((n_row, n_col), np.nan)
    for i in range(n_row):
        idx = np.where(~np.isnan(vals[i]))[0]
        if idx.size == 0:
            continue
        order = idx[np.lexsort((keys[i, idx], vals[i, idx]))]
        out[i, order] = np.arange(1, idx.size + 1, dtype="float64")
        cnt = idx.size
        out[i] = np.ceil(out[i] / cnt * N_QUANTILES).clip(1, N_QUANTILES)
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def my_nonoverlap(q: pd.DataFrame, r: pd.DataFrame, h: int):
    """非重叠 h 日持有：只在一组等距调仓日上取值，收益/换手/成本同一批日期。"""
    valid = r.index[r.notna().any(axis=1)]
    if len(valid) <= h:
        return None
    reb = valid[0::h]
    sq = q.reindex(index=reb, columns=r.columns)
    sr = r.reindex(index=reb, columns=r.columns)
    g1 = sr.where(sq == 1).mean(axis=1)
    g5 = sr.where(sq == N_QUANTILES).mean(axis=1)
    ok = g1.notna() & g5.notna()
    if ok.sum() < 8:
        return None
    sq = sq.loc[ok]
    ls = (g5 - g1)[ok]
    turns = []
    for k in (N_QUANTILES, 1):
        m = (sq == k).to_numpy(dtype=bool)
        prev = np.vstack([np.zeros((1, m.shape[1]), bool), m[:-1]])
        overlap = (m & prev).sum(axis=1).astype(float)
        size = m.sum(axis=1).astype(float)
        size[size == 0] = np.nan
        turns.append(1.0 - overlap / size)
    tt, tb = turns
    cost = (np.nan_to_num(tt) + np.nan_to_num(tb)) * (COST_BPS_PER_SIDE / 10000.0) * 2.0
    net = ls.to_numpy() - cost
    turn_mean = float((np.nanmean(tt) + np.nanmean(tb)) / 2.0)
    return {
        "n_periods": int(len(net)),
        "ls_mean": float(ls.mean()),
        "ls_net": float(net.mean()),
        "t_gross": float(ls.mean() / (ls.std(ddof=1) / math.sqrt(len(ls)))),
        "t_net": float(net.mean() / (net.std(ddof=1) / math.sqrt(len(net)))),
        "win_rate": float((net > 0).mean()),
        "turnover_period": turn_mean,
        "cost_per_period": float(np.nanmean(cost)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="reports/sector_scan_20261229")
    args = ap.parse_args()
    d = Path(args.data)
    pf, ff, cf = d / "panel_features.parquet", d / "fwd_returns.parquet", d / "scan_results.csv"
    for p in (pf, ff, cf):
        if not p.exists():
            print(f"缺少 {p}")
            return 2

    panel = pd.read_parquet(pf)
    fwd = pd.read_parquet(ff)
    res = pd.read_csv(cf, encoding="utf-8-sig")
    print(f"面板 {panel.shape}，前瞻 {fwd.shape}，结果 {len(res)} 行")

    binned: dict[tuple[str, int], pd.DataFrame] = {}
    cols = ["n_periods", "ls_mean", "ls_net", "t_gross", "t_net",
            "win_rate", "turnover_period", "cost_per_period"]
    worst = {c: (0.0, None) for c in cols}
    bad = 0
    for row in res.itertuples(index=False):
        feat, h, drc = row.feature, int(row.horizon), int(row.direction)
        fv = panel[feat] if drc > 0 else -panel[feat]
        if (feat, drc) not in binned:
            binned[(feat, drc)] = my_bins(fv)
        got = my_nonoverlap(binned[(feat, drc)], fwd[f"fwd{h}"], h)
        if got is None:
            continue
        for c in cols:
            a, b = float(getattr(row, c)), got[c]
            dev = abs(a - b) / max(1.0, abs(a), abs(b))
            if dev > worst[c][0]:
                worst[c] = (dev, f"{feat} h={h} dir={drc}")
            if dev > TOL:
                bad += 1
                if bad <= 10:
                    print(f"  偏差 {feat} h={h} dir={drc} {c}: csv={a!r} 复算={b!r}")
        # 恒等式
        ident = abs((got["ls_mean"] - got["ls_net"]) - got["cost_per_period"])
        if ident > 1e-12:
            print(f"  恒等式破 {feat} h={h}: ls_mean-ls_net-cost = {ident:.3e}")
        if abs(row.turnover_annual - got["turnover_period"] * TRADING_DAYS / h) > 1e-9:
            print(f"  年换手不等 {feat} h={h}")
        if abs(row.ls_net_annual - got["ls_net"] * TRADING_DAYS / h) > 1e-9:
            print(f"  年净收益不等 {feat} h={h}")

    print("\n逐列最大相对偏差：")
    for c in cols:
        dev, where = worst[c]
        print(f"  {c:20s} {dev:.3e}   {where}")
    print(f"\n结论：{'全部复算一致' if bad == 0 else f'有 {bad} 处偏差'}（容差 {TOL:g}）")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
