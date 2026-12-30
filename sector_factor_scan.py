#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
sector_factor_scan.py —— 行业因子全菜单穷举扫描（穷举法·第 2 步）

【用途】
对 sector_feature_panel.py 产出的 37 个特征 × 6 个持有尺度 × 正反双向，全量
计算 Rank IC、五分组收益、多空收益、换手成本，并做样本内/样本外切分与
多重比较校正（规则 12）。**不下结论、不做选择**，只输出一张按门槛排序的全表。

【输入】
  reports/sector_scan_20261229/panel_features.parquet
  reports/sector_scan_20261229/fwd_returns.parquet

【输出】
  scan_results.csv     —— 全表，每个「特征 × 尺度 × 方向」一行
  scan_summary.md      —— 通过门槛的候选清单 + 各类淘汰原因计数
  scan_meta.json       —— 检验总数 N、校正阈值、运行参数

【关键口径】（这几条是本脚本最容易被质疑的地方，逐条交代）

1. 截面 IC：每个交易日在 59 个行业横截面上算 Rank IC
   （特征秩 vs 前瞻收益秩的 Pearson；不用 scipy，等价 Spearman）。
   只测「同一天跨行业的排序能力」，因此日历类特征天然无效（同日同值），
   已在面板阶段剔除。

2. **重叠校正是本脚本的核心修正**。h 日持有、逐日滚动，IC 序列存在 h 阶自相关。
   若直接用 mean/std*sqrt(N) 算 t，t 值会被系统性放大 —— 这正是此前项目中
   "36 期算出 t=−3.4、扩到 44 期就失效"的技术原因之一。
   本脚本一律用 **Newey-West 标准误**，滞后阶取 lag = h−1：
       t = mean(IC) / NW_SE(IC, lag=h−1)
   h=1 时退化为普通 t 检验；h=20 时 t 会显著收缩，这是应有的。

3. 样本内 / 样本外：
       样本内 = 2023-04-20 ~ 2025-06-30
       样本外 = 2025-07-01 ~ 2026-12-25
   样本外**不参与筛选**，只用于验证。任何"看完样本外再改参数重跑"的行为
   都构成新检验，必须计入 N（规则 12 第 4 条）。

4. 多重比较：全表 N 在运行时动态统计并写入 meta。
       主判据 Bonferroni：双侧 |t| ≥ z(1 − 0.05/(2N))
       辅判据 FDR：Benjamini-Hochberg，q=0.10
   两者都输出，报告里必须同时给"未校正 p"与"校正后是否存活"。

5. 四道门（全过才算候选）：
       门1 样本内 |t_NW| ≥ Bonferroni 阈值
       门2 样本外同号 且 |t_NW| ≥ 2.0
       门3 样本内 IC_IR ≥ 0.3 且 样本内方向调整后 IC 正占比 ≥ 60%
       门4 样本内五分组单调（组均值与组序号的秩相关 ≥ 0.8）
   另标：样本外独立期数 < 24 的，一律打「功效不足」标记，不得进下一层。

6. 成本口径：单边 10bp（与 backtest.py 的 cost_bps_per_side=10 一致），一次调仓买卖两趟。
   换手 = 多空两腿（Top/底组）在"一个持有期"（h 个交易日）内的成分变动率，
   与 h 日前瞻收益的口径对齐；成本 = 两腿换手 × 单边 10bp × 2；
   年化换手 = 单腿平均换手 × (244/h)。
   （2026-12-30 修正：原用 shift(1) 的每日换手去扣 h 日收益、再按 244/h 年化，
     两处口径不一致，成本被低估约 h 倍——协作者 M-01。）

运行：& .venv\Scripts\python.exe sector_factor_scan.py
预计：3~10 分钟
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "reports" / "sector_scan_20261229"
SPLIT = pd.Timestamp("2025-07-01")
MIN_OOS_PERIODS = 24
COST_BPS_PER_SIDE = 10.0
N_QUANTILES = 5
FDR_Q = 0.10
TRADING_DAYS = 244
# 分箱并列的打破方式：固定种子随机。种子必须写死，重跑结果才可复现。
TIE_SEED = 20261230


# ----------------------------------------------------------------------------
# 统计工具（不依赖 scipy）
# ----------------------------------------------------------------------------
def nw_tstat(x: pd.Series, lag: int) -> float:
    """Newey-West 校正后的 t 值。lag=0 时退化为普通 t。"""
    x = x.dropna().astype(float)
    n = len(x)
    if n < 3:
        return float("nan")
    d = x - x.mean()
    gamma0 = float((d ** 2).mean())
    s = gamma0
    for k in range(1, min(lag, n - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        gk = float((d.iloc[k:] * d.iloc[:-k].values).sum()) / n
        s += 2.0 * w * gk
    s = max(s, 1e-12)
    se = math.sqrt(s / n)
    if se <= 0:
        return float("nan")
    return float(x.mean() / se)


def norm_two_sided_p(t: float) -> float:
    """正态近似双尾 p 值（无 scipy，erfc 足够精确）。"""
    if not np.isfinite(t):
        return 1.0
    return float(math.erfc(abs(t) / math.sqrt(2.0)))


def bonferroni_crit(n_tests: int, alpha: float = 0.05) -> float:
    """双侧 Bonferroni 临界 t（正态近似，二分反解）。"""
    target = alpha / max(n_tests, 1)
    lo, hi = 0.0, 8.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if math.erfc(mid / math.sqrt(2.0)) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def bh_fdr(pvals, q: float = FDR_Q) -> np.ndarray:
    """Benjamini-Hochberg，返回布尔数组（True = 通过 FDR）。"""
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    out = np.zeros(len(p), dtype=bool)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    thresh = q * np.arange(1, n + 1) / n
    hit = ranked <= thresh
    if hit.any():
        k = int(np.max(np.where(hit)[0]))
        cutoff = ranked[k]
        out[np.where(ok)[0]] = pv <= cutoff
    return out


def spearman(a, b) -> float:
    """秩相关（自己算，不调 scipy）。"""
    df = pd.DataFrame({"a": pd.Series(a).reset_index(drop=True),
                       "b": pd.Series(b).reset_index(drop=True)}).dropna()
    if len(df) < 3:
        return float("nan")
    return float(df["a"].rank().corr(df["b"].rank()))


def md_table(df: pd.DataFrame, cols: list, floatfmt: str = "{:.4f}") -> str:
    """自写 Markdown 表格（环境无 tabulate）。"""
    sub = df[cols]
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [head, sep]
    for _, row in sub.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (bool, np.bool_)):
                cells.append("是" if v else "否")
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                cells.append("NaN" if not np.isfinite(v) else floatfmt.format(float(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# 单个组合评估（rank 与分组由外层预算，避免重复）
# ----------------------------------------------------------------------------
def _turnover(membership: pd.DataFrame, lag: int = 1) -> float:
    """单腿一个持有期内的成分变动率（0~1）。Top/底组各算一次，用于成本与年化换手。

    12-30 修正（协作者 M-01）：原来固定 shift(1)，算出来是"每日"换手，却拿去扣一个
    h 日持有期的收益、再按 252/h 年化——两个口径对不上，成本被系统性低估（约 h 倍）。
    现改为 shift(lag)，lag = horizon，得到"一个持有期内换掉的比例"：
      - 每期成本 = 该期换手 × 单边费率 × 2（买卖各一次）
      - 年化换手 = 每期换手 × (252 / h)
    在"每 h 日调仓"与"每日滚动建仓"两种读法下都自洽。
    """
    prev = membership.shift(lag).fillna(False).astype(bool)
    overlap = (membership & prev).sum(axis=1)
    size = membership.sum(axis=1).replace(0, np.nan)
    turn = (1.0 - overlap / size).dropna()
    return float(turn.mean()) if len(turn) else float("nan")


def eval_combo(fr: pd.DataFrame, q: pd.DataFrame, r: pd.DataFrame, horizon: int) -> dict | None:
    """fr = 特征秩（date×industry），q = 分箱（1..5），r = 前瞻收益矩阵。"""
    rr = r.rank(axis=1, na_option="keep")
    ic = fr.corrwith(rr, axis=1).dropna()
    if len(ic) < 20:
        return None

    lag = max(horizon - 1, 0)
    t_all = nw_tstat(ic, lag)

    is_mask = ic.index < SPLIT
    oos_mask = ic.index >= SPLIT
    ic_is, ic_oos = ic[is_mask], ic[oos_mask]
    t_is = nw_tstat(ic_is, lag)
    t_oos = nw_tstat(ic_oos, lag)
    n_oos_periods = int(len(ic_oos) / max(horizon, 1))

    # 五分组：每日组内等权收益。门4（单调性）只在样本内评估，避免样本外漏进筛选。
    gdf = pd.DataFrame({
        f"g{g}": r.where(q == g).mean(axis=1) for g in range(1, N_QUANTILES + 1)
    })
    g_mean_is = gdf.loc[gdf.index < SPLIT].mean()
    mono = spearman(list(range(1, N_QUANTILES + 1)),
                    [g_mean_is.get(f"g{g}", np.nan) for g in range(1, N_QUANTILES + 1)])

    ls = gdf[f"g{N_QUANTILES}"] - gdf["g1"]
    top_excess = gdf[f"g{N_QUANTILES}"] - r.mean(axis=1)

    # 成本：两腿各按"一个持有期内"的换手计，买卖各一次（12-30 修正 M-01，原用每日换手）
    turn_top = _turnover(q == N_QUANTILES, horizon)
    turn_bot = _turnover(q == 1, horizon)
    turn_mean = ((turn_top + turn_bot) / 2.0
                 if (np.isfinite(turn_top) and np.isfinite(turn_bot)) else float("nan"))
    turn_annual = turn_mean * (TRADING_DAYS / max(horizon, 1))
    cost_per_period = (turn_top + turn_bot) * (COST_BPS_PER_SIDE / 10000.0) * 2.0

    ls_mean = float(ls.mean())
    ic_mean = float(ic.mean())
    # 门3（IC_IR / 正占比）只用样本内，与门1一致；ic_mean 仍作全样本展示列
    ic_is_mean = float(ic_is.mean()) if len(ic_is) else float("nan")
    ic_is_std = float(ic_is.std(ddof=1)) if len(ic_is) > 1 else float("nan")
    ic_ir = ic_is_mean / ic_is_std if (np.isfinite(ic_is_std) and ic_is_std > 0) else float("nan")
    ic_pos_ratio = float((ic_is > 0).mean()) if len(ic_is) else float("nan")

    return {
        "n_obs": int(len(ic)),
        "n_oos_periods": n_oos_periods,
        "ic_mean": ic_mean,
        "ic_ir": ic_ir,
        "ic_pos_ratio": ic_pos_ratio,
        "t_all": t_all,
        "t_is": t_is,
        "t_oos": t_oos,
        "ic_is": ic_is_mean,
        "ic_oos": float(ic_oos.mean()) if len(ic_oos) else float("nan"),
        **{f"gr{g}": float(g_mean_is.get(f"g{g}", np.nan)) for g in range(1, N_QUANTILES + 1)},
        "monotonic": mono,
        "top_excess": float(top_excess.mean()),
        # 下面是"旧口径"（每日重叠建仓）的对照列，一律 ov_ 前缀，不进结论、不进策略描述。
        # 策略口径统一由 eval_nonoverlap() 给出，字段名不带前缀（ls_mean/ls_net/cost_per_period 等）。
        "ov_ls_mean": ls_mean,
        "ov_ls_net": ls_mean - cost_per_period,
        "ov_turnover_period": turn_mean,
        "ov_turnover_annual": turn_annual,
        "p_raw": norm_two_sided_p(t_is),
    }


def bin_quantiles(df: pd.DataFrame, n_quantiles: int = N_QUANTILES,
                  seed: int = TIE_SEED) -> pd.DataFrame:
    """把特征矩阵分成 1..n 等量档（1 = 最低值）。分箱的唯一实现，扫描与可视化共用。

    整数型因子（X2_top10d10 有 42% 行业日为 0）单日大量并列，平均秩会把一整档摊平、
    甚至整档空缺；这里用固定种子随机 tie-break，让同值的行业被均匀铺进相邻档。
    """
    fr_eq = random_tiebreak_rank(df, seed)
    cnt = fr_eq.notna().sum(axis=1).replace(0, np.nan)
    rk_pct = fr_eq.div(cnt, axis=0)
    return np.ceil(rk_pct * n_quantiles).clip(1, n_quantiles).where(rk_pct.notna())


def _rebalance_dates(r: pd.DataFrame, horizon: int, offset: int = 0) -> pd.DatetimeIndex:
    """非重叠调仓日：在"有前瞻收益的日期"里，从 offset 起每隔 horizon 个交易日取一个。

    offset 决定相位（0..h-1）。相位会影响哪几天被选中，所以报告里要给出各相位的范围。
    """
    valid = r.index[r.notna().any(axis=1)]
    if len(valid) <= horizon:
        return pd.DatetimeIndex([])
    return valid[offset::horizon]


def nonoverlap_frame(q: pd.DataFrame, r: pd.DataFrame, horizon: int,
                     offset: int = 0) -> pd.DataFrame | None:
    """非重叠 h 日持有的逐期明细：index = 调仓日，列 = 两腿收益、两腿换手、成本、净。

    抽成独立函数有两个用处：① 逐期序列可以直接落盘，让别人拿它自己复算均值、t、胜率；
    ② eval_nonoverlap 只做统计，不再自己拼日期，避免"收益一套日期、换手另一套日期"。
    """
    reb = _rebalance_dates(r, horizon, offset)
    if len(reb) < 8:
        return None
    sub_q = q.reindex(index=reb, columns=r.columns)
    sub_r = r.reindex(index=reb, columns=r.columns)

    g1 = sub_r.where(sub_q == 1).mean(axis=1)
    g5 = sub_r.where(sub_q == N_QUANTILES).mean(axis=1)
    keep = g1.notna() & g5.notna()     # 某档当日空档 / 该日收益全缺 → 整期剔除
    if int(keep.sum()) < 8:
        return None
    sub_q = sub_q.loc[keep]

    out = pd.DataFrame({"g1": g1[keep], "g5": g5[keep]})
    out["ls"] = out["g5"] - out["g1"]
    for k, name in ((N_QUANTILES, "turn_top"), (1, "turn_bot")):
        m = (sub_q == k).fillna(False).astype(bool)
        prev = m.shift(1).fillna(False).astype(bool)
        overlap = (m & prev).sum(axis=1)
        size = m.sum(axis=1).replace(0, np.nan)
        out[name] = (1.0 - overlap / size).fillna(0.0)
    out["turn"] = (out["turn_top"] + out["turn_bot"]) / 2.0
    out["cost"] = (out["turn_top"] + out["turn_bot"]) * (COST_BPS_PER_SIDE / 10000.0) * 2.0
    out["net"] = out["ls"] - out["cost"]
    return out


def eval_nonoverlap(q: pd.DataFrame, r: pd.DataFrame, horizon: int,
                    offset: int = 0) -> dict:
    """非重叠 h 日持有策略：每 h 个交易日调仓一次，收益 / 换手 / 成本同在一个样本上。

    与 eval_combo 的区别（这是协作者 M-01 要求的"共同样本口径"）：
      - eval_combo 的 ls 是"每天开一个新仓、持有 h 天"的重叠均值，成本却是按一个
        持有期收的——两者样本不同；
      - 这里只在调仓日上取值，每期收益是 [t, t+h] 的真实持有收益，相邻两期不重叠，
        换手是相邻两个调仓日的成分差异，成本逐期扣。n 就是真实期数，不再除以 h 估算；
      - 收益、换手、成本的日期集合完全一致（由 nonoverlap_frame 的 keep 过滤保证）。
    首期按"从空仓建仓"处理：两腿换手各记 1.0（满仓买入），故首期成本偏高，属保守。
    """
    f = nonoverlap_frame(q, r, horizon, offset)
    if f is None:
        return {}
    ls = f["ls"]
    net = f["net"]
    n = int(len(f))
    turn_mean = float(f["turn"].mean())
    cost_per_period = float(f["cost"].mean())
    net_mean = float(net.mean())
    net_std = float(net.std(ddof=1)) if n > 1 else float("nan")
    t_net = net_mean / (net_std / np.sqrt(n)) if (np.isfinite(net_std) and net_std > 0) else float("nan")
    dur = (ls.index[-1] - ls.index[0]).days
    n_per_year = TRADING_DAYS / max(horizon, 1)

    is_net = net[net.index < SPLIT]
    oos_net = net[net.index >= SPLIT]
    return {
        "n_periods": n,
        "phase_offset": offset,
        "years": round(dur / 365.25, 2),
        "ls_mean": float(ls.mean()),
        "ls_net": net_mean,
        "ls_net_annual": net_mean * n_per_year,
        "t_gross": float(ls.mean() / (ls.std(ddof=1) / np.sqrt(len(ls)))) if len(ls) > 1 and ls.std(ddof=1) > 0 else float("nan"),
        "t_net": float(t_net),
        "win_rate": float((net > 0).mean()),
        "turnover_period": turn_mean,
        "turnover_annual": turn_mean * n_per_year,
        "cost_per_period": cost_per_period,
        "is_net": float(is_net.mean()) if len(is_net) else float("nan"),
        "oos_net": float(oos_net.mean()) if len(oos_net) else float("nan"),
        "is_n": int(len(is_net)),
        "oos_n": int(len(oos_net)),
    }


def verdict(row: dict, crit_t: float) -> tuple[bool, str]:
    """四道门判定，返回 (是否全过, 淘汰原因)。"""
    reasons = []
    t_is = row.get("t_is", np.nan)
    t_oos = row.get("t_oos", np.nan)
    ic_ir = row.get("ic_ir", np.nan)
    pos = row.get("ic_pos_ratio", np.nan)
    mono = row.get("monotonic", np.nan)
    n_oos = row.get("n_oos_periods", 0)

    if not np.isfinite(t_is) or abs(t_is) < crit_t:
        reasons.append("门1未过:样本内|t|不足")
    if not np.isfinite(t_oos) or abs(t_oos) < 2.0:
        reasons.append("门2未过:样本外|t|<2")
    elif np.isfinite(t_is) and np.sign(t_is) != np.sign(t_oos):
        reasons.append("门2未过:样本外反向")
    if not np.isfinite(ic_ir) or ic_ir < 0.3:
        reasons.append("门3未过:IC_IR<0.3")
    if not np.isfinite(pos) or pos < 0.6:
        reasons.append("门3未过:IC正占比<60%")
    if not np.isfinite(mono) or mono < 0.8:
        reasons.append("门4未过:分组不单调")
    if n_oos < MIN_OOS_PERIODS:
        reasons.append("功效不足:样本外期数<24")
    return (len(reasons) == 0), ("通过" if not reasons else "; ".join(reasons))


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def random_tiebreak_rank(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """按行（交易日）排名，并列处用固定种子的随机次序打破，返回 1..n 的秩。

    为什么不用 rank(method="first")：pandas 的 first 按列顺序破并列，而列顺序
    就是行业代码顺序。对 X2_top10d10 这类整数因子（42% 的行业日为 0），同一天
    大量并列值会被按代码先后依次塞进最低几档，等于「按代码分档」而不是
    「按值分档」，给横截面引入了固定偏倚（同一批行业在多数交易日固定落在同一档）。
    随机 tie-break 后，同值行业中谁落哪一档与代码无关；固定种子保证可复现。
    """
    vals = df.to_numpy(dtype="float64", copy=True)
    n_row = vals.shape[0]
    n_col = vals.shape[1]
    out = np.full((n_row, n_col), np.nan, dtype="float64")
    rng = np.random.default_rng(seed)
    keys = rng.random((n_row, n_col))
    for i in range(n_row):
        v = vals[i]
        m = np.isfinite(v)
        if not m.any():
            continue
        idx = np.flatnonzero(m)
        # lexsort 以最后一个键为主键：先按值升序，值相同再按随机键升序
        order = idx[np.lexsort((keys[i, idx], v[idx]))]
        out[i, order] = np.arange(1, idx.size + 1, dtype="float64")
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def main() -> int:
    pf = DATA_DIR / "panel_features.parquet"
    ff = DATA_DIR / "fwd_returns.parquet"
    for p in (pf, ff):
        if not p.exists():
            print(f"缺少输入：{p}\n请先运行 sector_feature_panel.py")
            return 2

    panel = pd.read_parquet(pf)
    fwd = pd.read_parquet(ff)
    features = list(panel.columns.get_level_values(0).unique())
    horizons = sorted(int(c.replace("fwd", "")) for c in fwd.columns.get_level_values(0).unique())
    print(f"特征 {len(features)} 个，尺度 {horizons}，交易日 {panel.shape[0]} 行")

    rows = []
    for fi, feat in enumerate(features, 1):
        f_raw = panel[feat]
        if int(f_raw.notna().sum().sum()) < 5000:
            print(f"  [{fi}/{len(features)}] {feat}: 有效值过少，跳过")
            continue

        for direction in (1, -1):
            fv = f_raw if direction > 0 else -f_raw
            # IC 仍走平均秩（与图 B 一致）；分箱走共享的 bin_quantiles（固定种子随机 tie-break）
            fr = fv.rank(axis=1, na_option="keep")
            q = bin_quantiles(fv)

            for h in horizons:
                res = eval_combo(fr, q, fwd[f"fwd{h}"], h)
                if res is None:
                    continue
                # 重叠口径（门1-3 与历史可比）之后再补一套非重叠策略口径（M-01 要求）
                res.update(eval_nonoverlap(q, fwd[f"fwd{h}"], h))
                res.update({"feature": feat, "horizon": h, "direction": direction})
                rows.append(res)

        if fi % 5 == 0:
            print(f"  [{fi}/{len(features)}] 已处理 {feat}")

    res = pd.DataFrame(rows)
    if res.empty:
        print("没有产出任何结果")
        return 3

    n_tests = len(res)
    crit_t = bonferroni_crit(n_tests)
    fdrok = bh_fdr(res["p_raw"].to_numpy(), q=FDR_Q)
    res["crit_t_bonferroni"] = crit_t
    res["p_fdr_pass"] = fdrok

    vs = [verdict(r, crit_t) for r in res.to_dict("records")]
    res["pass_all"] = [v[0] for v in vs]
    res["reason"] = [v[1] for v in vs]

    res = res.sort_values(["pass_all", "t_is"], ascending=[False, False]).reset_index(drop=True)
    cols = ["feature", "horizon", "direction", "pass_all", "reason",
            "t_is", "t_oos", "t_all", "p_raw", "p_fdr_pass",
            "ic_is", "ic_oos", "ic_mean", "ic_ir", "ic_pos_ratio", "monotonic",
            "gr1", "gr2", "gr3", "gr4", "gr5", "top_excess",
            # 策略口径（唯一口径）：非重叠 h 日持有，收益/换手/成本在同一批调仓日上
            "n_periods", "phase_offset", "years", "ls_mean", "ls_net", "ls_net_annual",
            "t_gross", "t_net", "win_rate", "turnover_period", "turnover_annual",
            "cost_per_period", "is_net", "oos_net", "is_n", "oos_n",
            # 旧口径（每日重叠建仓）仅供比对，不作结论
            "n_obs", "n_oos_periods", "ov_ls_mean", "ov_ls_net",
            "ov_turnover_period", "ov_turnover_annual"]
    res[cols].to_csv(DATA_DIR / "scan_results.csv", index=False, encoding="utf-8-sig")

    passed = res[res["pass_all"]]
    # 候选组合的逐期明细落盘：别人可以拿这份序列自己复算均值 / t / 胜率 / 换手，不用信汇总
    series = []
    for _, row in passed.iterrows():
        feat, h, drc = row["feature"], int(row["horizon"]), int(row["direction"])
        fv2 = panel[feat] if drc > 0 else -panel[feat]
        fr2 = nonoverlap_frame(bin_quantiles(fv2), fwd[f"fwd{h}"], h)
        if fr2 is None:
            continue
        fr2 = fr2.copy()
        fr2["feature"], fr2["horizon"], fr2["direction"] = feat, h, drc
        series.append(fr2)
    if series:
        pd.concat(series).reset_index().rename(
            columns={"index": "rebalance_date"}).to_csv(
            DATA_DIR / "nonoverlap_series.csv", index=False, encoding="utf-8-sig")

    fail = res[~res["pass_all"]]
    cnt: dict[str, int] = {}
    for reason in fail["reason"].fillna(""):
        for seg in str(reason).split("; "):
            if seg:
                cnt[seg] = cnt.get(seg, 0) + 1

    lines = [
        "# 行业因子穷举扫描 · 结果摘要",
        "",
        f"- 检验总数 N = **{n_tests}**（{len(features)} 特征 × {len(horizons)} 尺度 × 2 方向）",
        f"- Bonferroni 临界值（α=0.05）|t| ≥ **{crit_t:.3f}**",
        f"- FDR(q=10%) 存活：**{int(fdrok.sum())}** 个",
        f"- 四道门全过：**{len(passed)}** 个",
        "",
        "## 淘汰原因分布（一行可命中多条）",
        "",
    ]
    for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {k}: {v}")

    lines += ["", "## 通过四道门的候选（策略口径 = 非重叠 h 日持有）", ""]
    if passed.empty:
        lines.append("**无。** 全菜单 0 个组合通过四道门 —— 这是一个有效结论，不是失败。")
    else:
        lines.append(md_table(passed.head(30), [
            "feature", "horizon", "direction", "t_is", "t_oos",
            "ic_is", "ic_oos", "ic_ir", "monotonic",
            "ls_net", "t_net", "turnover_annual", "n_periods"]))

    lines += ["", "## 样本内 |t| 最高的 15 个（不论是否通过）", ""]
    lines.append(md_table(res.head(15), [
        "feature", "horizon", "direction", "t_is", "t_oos",
        "ic_is", "ic_oos", "reason"]))

    (DATA_DIR / "scan_summary.md").write_text("\n".join(lines), encoding="utf-8")

    meta = {
        "scanned_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "n_tests": int(n_tests),
        "n_features": len(features),
        "horizons": horizons,
        "crit_t_bonferroni": round(float(crit_t), 4),
        "fdr_q": FDR_Q,
        "n_pass_fdr": int(fdrok.sum()),
        "n_pass_all": int(len(passed)),
        "split_date": str(SPLIT.date()),
        "min_oos_periods": MIN_OOS_PERIODS,
        "cost_bps_per_side": COST_BPS_PER_SIDE,
        "nw_lag": "h-1",
        "nonoverlap_series": "nonoverlap_series.csv = 四门全过候选的逐期明细（调仓日/两腿收益/换手/成本/净），供独立复算",
        "bin_tiebreak": f"random(fixed_seed={TIE_SEED})",
        "nonoverlap": ("primary fields ls_mean/ls_net/ls_net_annual/turnover_*/cost_per_period "
                       "= non-overlapping h-day holding, fixed phase offset=0, cost on same "
                       "rebalance dates, entry charged as full turnover; ov_* columns are the "
                       "legacy daily-overlap caliber kept for comparison only"),
    }
    (DATA_DIR / "scan_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n完成：N={n_tests}，Bonferroni 临界 |t|≥{crit_t:.3f}")
    print(f"  FDR 存活 {int(fdrok.sum())}，四门全过 {len(passed)}")
    print(f"  输出：{DATA_DIR / 'scan_results.csv'}")
    print(f"       {DATA_DIR / 'scan_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
