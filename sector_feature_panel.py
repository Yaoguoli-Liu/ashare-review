#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
sector_feature_panel.py —— 行业轮动因子面板构建（穷举法·第 1 步）

【用途】
把 industry_daily / stock_daily 两张本地表，加工成「日期 × (特征, 行业)」的
宽表矩阵，供 sector_factor_scan.py 做全菜单穷举扫描。本脚本只算特征，不做任何
检验、不下任何结论。

【输入】（全部只读，不写库、不联网）
  industry_daily  (trade_date, industry, close, pct_chg, amount)  ← 59 可排序行业 × 894 交易日
  stock_daily     (trade_date, ts_code, industry, close, pct_chg) ← 435.7 万行 / 5,032 只

【输出】
  reports/sector_scan_20261229/panel_features.parquet
      index = trade_date；columns = MultiIndex(feature, industry)
  reports/sector_scan_20261229/fwd_returns.parquet
      index = trade_date；columns = MultiIndex(fwdN, industry)
  reports/sector_scan_20261229/panel_meta.json
      行数、列数、日期范围、特征清单、NaN 比例

【关键口径与假设】（这几条决定结果可不可信，务必先看）

1. 产业分类：剔除 industry == '未分类'，保留 59 个行业。
   ⚠ 已知偏差：行业映射只有 2026-12-16 / 12-18 两期快照，2023-2025 年的行业归属
   是用今天的分类回填的。凡依赖「行业内构成的」特征（B 族广度、K1 抱团度）受
   幸存者与分类漂移影响最大，结论里必须标注。

2. 前瞻收益全部按「T 日收盘出信号 → T+1 收盘建仓 → 持有 h 日」计算：
       fwd_h(T) = close(T+1+h) / close(T+1) − 1
   ⚠ 与项目主口径（T+1 开盘建仓）差在开盘→收盘那一段，此处偏保守（少赚不虚高）。
   绝不用 close(T+h)/close(T)−1，那会把 T+1 当日收益算进"已知"，产生前视偏差。

3. 所有滚动窗口都在「该行业自己的交易日序列」上按行滚动，不跨行业。
   窗口 min_periods 一律取 max(3, w//2)，保证早期不整段 NaN，但前 1/2 窗口内的
   值属"半成熟"，扫描时不做额外截断（由样本切分统一处理）。

4. 量能类（Q 族）与拥挤类（C 族）只能用 amount（成交额），**没有换手率**
   —— 库里无流通股本字段。因此"换手"一律是"成交额相对自身历史"的代理，
   跨行业比较受市值规模影响，这是本面板的固有局限。

5. 相关性类：K2/K3 的「市场收益」= 59 个行业当日 pct_chg 的等权均值（非真实指数），
   仅作 beta 的参照基准。
   K1「抱团度」用「行业内个股 pct_chg 的截面标准差取负」代理，不是严格的
   两两相关系数（后者在 435 万行上不可行）。离散度小 = 齐涨齐跌 = 抱团度高。

6. 日历类（月份、月初月末、季末）**不在本面板中出现**。原因：同一天对 59 个行业
   取的是同一个值，截面排序恒等，Rank IC 必然为 0/NaN。日历只能当"分样本维度"
   在扫描阶段做子样本复验，不能作为横截面因子。

7. 涨停情绪类已剔除：P3 的涨停统计表仅覆盖 2026-12-07~12-28（约 15 个交易日），
   不足回测，故 A11 族整体不做。

【特征清单】（37 个）
  A1 动量  M1_ret5/M1_ret10/M1_ret20/M1_ret60/M1_ret120, M2_accel, M3_mom12_1
  A2 反转  R1_rev1/R1_rev3/R1_rev5, R2_draw20
  A3 波动  V1_std10/V1_std20/V1_std60, V2_down20, V3_rng20
  A4 量能  Q1_amtshare, Q2_amtma20, Q3_amttrend, Q4_pvcorr20
  A5 广度  B1_up, B2_above20, B3_hilo, B4_breadth_chg
  A6 拥挤  C1_bias20, C2_pos60, C3_amtz60, C4_amtz5
  A7 结构  S1_hhll, S2_ir20, S3_channel20, S4_break60
  A8 协动  K1_herd, K2_beta60, K3_betashift
  A9 排名  X1_rankchg5, X2_top10d10

运行：& .venv\Scripts\python.exe sector_feature_panel.py
预计：2~5 分钟（主要耗在 stock_daily 的 5032 组 rolling）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import db  # noqa: E402

OUT_DIR = BASE / "reports" / "sector_scan_20261229"
HORIZONS = (1, 3, 5, 10, 20, 60)
DROP_INDUSTRY = {"未分类"}


def _win(w: int) -> int:
    # min_periods 不得超过窗口本身（w=1 时原式 =3 会触发 ValueError）
    return min(w, max(3, w // 2))


# ----------------------------------------------------------------------------
# 1. 取数
# ----------------------------------------------------------------------------
def load_matrices():
    """返回 (px, pc, am)，三者均为 date × industry 宽表并已对齐同一 index/columns。"""
    df = db.query(
        "SELECT trade_date, industry, close, pct_chg, amount FROM industry_daily "
        "WHERE industry IS NOT NULL ORDER BY trade_date, industry"
    )
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df[~df["industry"].isin(DROP_INDUSTRY)]
    df = df.drop_duplicates(subset=["trade_date", "industry"], keep="last")

    px = df.pivot(index="trade_date", columns="industry", values="close").sort_index()
    pc = df.pivot(index="trade_date", columns="industry", values="pct_chg").sort_index() / 100.0
    am = df.pivot(index="trade_date", columns="industry", values="amount").sort_index()
    am = am.reindex(index=px.index, columns=px.columns)
    pc = pc.reindex(index=px.index, columns=px.columns)
    px = px.astype(float)
    pc = pc.astype(float)
    am = am.astype(float)
    return px, pc, am


def load_stock_agg() -> pd.DataFrame:
    """从个股日线聚合出行业级广度指标。返回 long 表：trade_date, industry, B1_up..."""
    sd = db.query(
        "SELECT trade_date, ts_code, industry, close, pct_chg FROM stock_daily "
        "WHERE industry IS NOT NULL AND close IS NOT NULL AND close > 0"
    )
    sd["trade_date"] = pd.to_datetime(sd["trade_date"])
    sd = sd[~sd["industry"].isin(DROP_INDUSTRY)]
    sd = sd.sort_values(["ts_code", "trade_date"], kind="mergesort")

    g = sd.groupby("ts_code", sort=False)["close"]
    ma20 = g.transform(lambda s: s.rolling(20, min_periods=10).mean())
    hi60 = g.transform(lambda s: s.rolling(60, min_periods=20).max())
    lo60 = g.transform(lambda s: s.rolling(60, min_periods=20).min())

    sd["above20"] = np.where(np.isfinite(ma20), (sd["close"] > ma20).astype(float), np.nan)
    sd["is_hi"] = np.where(np.isfinite(hi60), (sd["close"] >= hi60 * 0.9999).astype(float), np.nan)
    sd["is_lo"] = np.where(np.isfinite(lo60), (sd["close"] <= lo60 * 1.0001).astype(float), np.nan)
    sd["is_up"] = (sd["pct_chg"] > 0).astype(float)

    agg = (
        sd.groupby(["trade_date", "industry"], observed=True)
        .agg(
            n=("ts_code", "size"),
            B1_up=("is_up", "mean"),
            B2_above20=("above20", "mean"),
            _hi=("is_hi", "mean"),
            _lo=("is_lo", "mean"),
            _disp=("pct_chg", "std"),
        )
        .reset_index()
    )
    agg = agg[agg["n"] >= 5].copy()
    agg["B3_hilo"] = agg["_hi"].fillna(0.0) - agg["_lo"].fillna(0.0)
    agg["K1_herd"] = -agg["_disp"]
    return agg[["trade_date", "industry", "B1_up", "B2_above20", "B3_hilo", "K1_herd"]]


# ----------------------------------------------------------------------------
# 2. 特征计算（每个函数返回 dict[str, DataFrame]，DataFrame 均为 date × industry）
# ----------------------------------------------------------------------------
def feat_momentum(px: pd.DataFrame) -> dict:
    out = {}
    for n in (5, 10, 20, 60, 120):
        out[f"M1_ret{n}"] = px / px.shift(n) - 1.0
    out["M2_accel"] = out["M1_ret5"] - out["M1_ret20"] / 4.0
    out["M3_mom12_1"] = out["M1_ret120"] - out["M1_ret20"]
    return out


def feat_reversal(px: pd.DataFrame, pc: pd.DataFrame) -> dict:
    out = {}
    for n in (1, 3, 5):
        out[f"R1_rev{n}"] = -pc.rolling(n, min_periods=_win(n)).sum()
    out["R2_draw20"] = px / px.rolling(20, min_periods=5).max() - 1.0
    return out


def feat_vol(px: pd.DataFrame, pc: pd.DataFrame) -> dict:
    out = {}
    for n in (10, 20, 60):
        out[f"V1_std{n}"] = pc.rolling(n, min_periods=_win(n)).std()
    neg = pc.clip(upper=0.0)
    out["V2_down20"] = np.sqrt((neg ** 2).rolling(20, min_periods=5).mean())
    out["V3_rng20"] = (
        (px.rolling(20, min_periods=5).max() - px.rolling(20, min_periods=5).min())
        / px.rolling(20, min_periods=5).mean()
    )
    return out


def feat_volume(am: pd.DataFrame, pc: pd.DataFrame) -> dict:
    out = {}
    out["Q1_amtshare"] = am.div(am.sum(axis=1), axis=0)
    out["Q2_amtma20"] = am / am.rolling(20, min_periods=5).mean()
    out["Q3_amttrend"] = (
        am.rolling(5, min_periods=3).mean() / am.rolling(20, min_periods=5).mean() - 1.0
    )
    mx = pc.rolling(20, min_periods=10).mean()
    my = am.rolling(20, min_periods=10).mean()
    sx = pc.rolling(20, min_periods=10).std()
    sy = am.rolling(20, min_periods=10).std()
    cxy = (pc * am).rolling(20, min_periods=10).mean() - mx * my
    out["Q4_pvcorr20"] = cxy / (sx * sy)
    return out


def feat_congestion(px: pd.DataFrame, am: pd.DataFrame) -> dict:
    out = {}
    out["C1_bias20"] = px / px.rolling(20, min_periods=5).mean() - 1.0
    out["C2_pos60"] = px / px.rolling(60, min_periods=20).max()
    m60 = am.rolling(60, min_periods=20).mean()
    s60 = am.rolling(60, min_periods=20).std()
    z = (am - m60) / s60
    out["C3_amtz60"] = z
    out["C4_amtz5"] = z.rolling(5, min_periods=3).mean()
    return out


def feat_structure(px: pd.DataFrame, pc: pd.DataFrame) -> dict:
    out = {}
    up1 = px > px.shift(10)
    up2 = px.shift(10) > px.shift(20)
    s1 = (up1 & up2).astype(float)
    out["S1_hhll"] = s1.where(px.shift(20).notna())
    ret20 = px / px.shift(20) - 1.0
    vol20 = pc.rolling(20, min_periods=10).std()
    out["S2_ir20"] = ret20 / (vol20 * np.sqrt(20.0))
    hh = px.rolling(20, min_periods=5).max()
    ll = px.rolling(20, min_periods=5).min()
    out["S3_channel20"] = (hh - ll) / px.rolling(20, min_periods=5).mean()
    out["S4_break60"] = px / px.rolling(60, min_periods=20).max().shift(1) - 1.0
    return out


def feat_corr(pc: pd.DataFrame) -> dict:
    out = {}
    mkt = pc.mean(axis=1)

    def beta(win: int) -> pd.DataFrame:
        mp = pc.rolling(win, min_periods=_win(win)).mean()
        mm = mkt.rolling(win, min_periods=_win(win)).mean()
        cov = pc.mul(mkt, axis=0).rolling(win, min_periods=_win(win)).mean() - mp.mul(mm, axis=0)
        var = (mkt ** 2).rolling(win, min_periods=_win(win)).mean() - mm ** 2
        return cov.div(var, axis=0)

    out["K2_beta60"] = beta(60)
    out["K3_betashift"] = beta(20) - beta(40)
    return out


def feat_rank(px: pd.DataFrame) -> dict:
    out = {}
    ret5 = px / px.shift(5) - 1.0
    rk = ret5.rank(axis=1, pct=True, na_option="keep")
    out["X1_rankchg5"] = rk - rk.shift(5)
    n_ind = px.shape[1]
    top = (rk >= 1.0 - 10.0 / n_ind).astype(float).where(rk.notna())
    out["X2_top10d10"] = top.rolling(10, min_periods=5).sum()
    return out


def breadth_matrices(agg: pd.DataFrame, px: pd.DataFrame) -> dict:
    """把 long 表的广度指标转成 date × industry 矩阵，并派生 B4。"""
    out = {}
    for col in ("B1_up", "B2_above20", "B3_hilo", "K1_herd"):
        m = agg.pivot(index="trade_date", columns="industry", values=col)
        out[col] = m.reindex(index=px.index, columns=px.columns)
    b1 = out["B1_up"]
    out["B4_breadth_chg"] = (
        b1.rolling(5, min_periods=3).mean() - b1.rolling(20, min_periods=10).mean()
    )
    return out


# ----------------------------------------------------------------------------
# 3. 主流程
# ----------------------------------------------------------------------------
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/4] 读取行业日线 ...")
    px, pc, am = load_matrices()
    print(f"      矩阵形状 {px.shape[0]} 交易日 × {px.shape[1]} 行业"
          f"（{px.index.min().date()} ~ {px.index.max().date()}）")

    print("[2/4] 计算行业级特征 ...")
    feats: dict[str, pd.DataFrame] = {}
    feats.update(feat_momentum(px))
    feats.update(feat_reversal(px, pc))
    feats.update(feat_vol(px, pc))
    feats.update(feat_volume(am, pc))
    feats.update(feat_congestion(px, am))
    feats.update(feat_structure(px, pc))
    feats.update(feat_corr(pc))
    feats.update(feat_rank(px))
    print(f"      行业级特征 {len(feats)} 个")

    print("[3/4] 聚合个股广度（5032 只，较慢）...")
    agg = load_stock_agg()
    feats.update(breadth_matrices(agg, px))
    print(f"      特征合计 {len(feats)} 个")

    # 组装成 (feature, industry) 双列索引宽表
    panel = pd.concat(feats, axis=1)
    panel.index.name = "trade_date"
    panel = panel.sort_index(axis=1)

    print("[4/4] 计算前瞻收益 ...")
    base = px.shift(-1)  # T+1 收盘建仓基准
    fwd = {}
    for h in HORIZONS:
        fwd[f"fwd{h}"] = px.shift(-(h + 1)) / base - 1.0
    fwd_df = pd.concat(fwd, axis=1)
    fwd_df.index.name = "trade_date"
    fwd_df = fwd_df.sort_index(axis=1)

    panel.to_parquet(OUT_DIR / "panel_features.parquet")
    fwd_df.to_parquet(OUT_DIR / "fwd_returns.parquet")

    nan_ratio = panel.isna().mean().groupby(level=0).mean().sort_values(ascending=False)
    meta = {
        "built_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "trading_days": int(panel.shape[0]),
        "industries": int(px.shape[1]),
        "n_features": int(len(feats)),
        "n_cells": int(panel.size),
        "date_range": [str(px.index.min().date()), str(px.index.max().date())],
        "horizons": list(HORIZONS),
        "feature_nan_ratio": {k: round(float(v), 4) for k, v in nan_ratio.items()},
        "dropped": ["A10 日历族（截面内同值，IC 恒 0，改为分样本维度）",
                     "A11 涨停情绪族（数据仅 2026-12-07~12-28，不足回测）"],
        "known_biases": [
            "行业分类用 2026-12 快照回填历史，存在分类漂移与幸存者偏差",
            "无流通股本，量能类为成交额相对量，非真实换手率",
            "K1 抱团度为行业内截面离散度取负，非严格两两相关",
            "前瞻收益用 T+1 收盘建仓近似，略保守于 T+1 开盘",
        ],
    }
    (OUT_DIR / "panel_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n完成。输出目录：", OUT_DIR)
    print(f"  面板 {panel.shape}，前瞻收益 {fwd_df.shape}")
    print("  NaN 比例最高的 5 个特征：")
    for k, v in nan_ratio.head(5).items():
        print(f"    {k:16s} {v:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
