#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
sector_factor_viz.py —— 穷举扫描结果可视化（穷举法·第 3 步 / 规则 2）

【用途】
把 scan_results.csv 变成可"看"的图，让人在看数字之前先看形态。
规则 2 的要求是"呈现过程而非结论、先邀请人工直觉"，所以本脚本只画图、
不做任何取舍判断。

【输入】
  reports/sector_scan_20261229/scan_results.csv
  reports/sector_scan_20261229/panel_features.parquet
  reports/sector_scan_20261229/fwd_returns.parquet

【输出】
  reports/sector_scan_20261229/scan_report.html   （单文件，离线可看，plotly 内嵌）

【三张图，各自回答一个问题】
  图 A 样本内 t vs 样本外 t 散点
       → 回答"这片地里到底有没有东西"。右上象限（双正）才是候选；
         左上（样本内正、样本外负）就是过拟合的典型形状。
         这条 45° 对角线是判读全场的第一眼。
  图 B 头部组合的累计 IC 曲线
       → 回答"信号是持续的还是一次性事件堆出来的"。
         曲线如果只靠某一段陡升，那是样本内特例，不是规律。
  图 C 头部组合的五分组平均收益柱
       → 回答"是单调递增，还是只有一头有效"。
         单调 = 因子在排序；只有一头翘 = 只在极端值上有信息。

【口径】
  头部组合 = 通过四道门的组合优先，不足 TOP_N 个时按 t_is 从高到低补齐。
  （scan_results.csv 已按 pass_all、t_is 降序排列，故直接取前 TOP_N 个。）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# 12-30 修正（协作者 M-02）：分箱必须与扫描脚本共用同一套实现，否则图 C 与门4 各说一套。
from sector_factor_scan import SPLIT, bin_quantiles

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "reports" / "sector_scan_20261229"
OUT_HTML = DATA_DIR / "scan_report.html"
TOP_N = 5


def fig_scatter_is_oos(res: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    hs = sorted(res["horizon"].unique())
    for h in hs:
        d = res[res["horizon"] == h]
        fig.add_trace(go.Scatter(
            x=d["t_is"], y=d["t_oos"], mode="markers", name=f"{h} 日",
            marker=dict(size=6, opacity=0.65),
            text=[f"{r.feature}(dir={r.direction})" for r in d.itertuples()],
            hovertemplate="%{text}<br>IS t=%{x:.2f}<br>OOS t=%{y:.2f}<extra></extra>",
        ))
    lim = 5.0
    fig.add_shape(type="line", x0=-lim, y0=-lim, x1=lim, y1=lim,
                  line=dict(color="grey", dash="dot", width=1))
    fig.add_shape(type="line", x0=0, y0=-lim, x1=0, y1=lim,
                  line=dict(color="lightgrey", width=1))
    fig.add_shape(type="line", x0=-lim, y0=0, x1=lim, y1=0,
                  line=dict(color="lightgrey", width=1))
    fig.add_annotation(x=3.6, y=4.2, text="右上：两段都有效<br>（唯一值得看的象限）",
                       showarrow=False, font=dict(size=11, color="green"))
    fig.add_annotation(x=3.6, y=-3.6, text="右下：样本内有效、样本外反向<br>（过拟合的典型形状）",
                       showarrow=False, font=dict(size=11, color="crimson"))
    fig.update_layout(
        title="图 A｜样本内 t vs 样本外 t（每点=一个「特征×尺度×方向」）",
        xaxis_title="样本内 t（Newey-West）", yaxis_title="样本外 t（Newey-West）",
        height=620, template="plotly_white",
    )
    fig.update_xaxes(range=[-lim, lim])
    fig.update_yaxes(range=[-lim, lim])
    return fig


def _cum_ic(f: pd.DataFrame, r: pd.DataFrame) -> pd.Series:
    fr = f.rank(axis=1, na_option="keep")
    rr = r.rank(axis=1, na_option="keep")
    return fr.corrwith(rr, axis=1).dropna().cumsum()


def fig_cum_ic(panel: pd.DataFrame, fwd: pd.DataFrame, picks: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for _, row in picks.iterrows():
        feat, h, d = row["feature"], int(row["horizon"]), int(row["direction"])
        f = panel[feat] if d > 0 else -panel[feat]
        s = _cum_ic(f, fwd[f"fwd{h}"])
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, mode="lines",
            name=f"{feat} · {h}日 · {'正' if d > 0 else '反'}",
            hovertemplate="%{x|%Y-%m-%d}<br>累计IC=%{y:.2f}<extra></extra>",
        ))
    fig.add_hline(y=0, line=dict(color="grey", width=1))
    fig.update_layout(
        title="图 B｜头部组合的累计 IC（看形态是否持续，而非只看终点）",
        xaxis_title="日期", yaxis_title="累计 Rank IC",
        height=460, template="plotly_white",
        legend=dict(orientation="h", y=-0.18),
    )
    return fig


def group_means(f: pd.DataFrame, r: pd.DataFrame, is_mask, n_bins: int = 5) -> list[float]:
    """图 C 的分档平均收益（%／期）：分箱走 bin_quantiles，只在 is_mask 指定的日期上取值。

    单独抽成函数是为了能被测试直接调用——图上的五根柱子与扫描写进 CSV 的 gr1..gr5
    必须是同一套代码算出来的，否则表和图会各说一套（协作者 M-02 的原话）。
    """
    q = bin_quantiles(f, n_bins)
    return [float(r.where(q == g)[is_mask].mean(axis=1).mean() * 100)
            for g in range(1, n_bins + 1)]


def fig_groups(panel: pd.DataFrame, fwd: pd.DataFrame, picks: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for _, row in picks.iterrows():
        feat, h, d = row["feature"], int(row["horizon"]), int(row["direction"])
        f = panel[feat] if d > 0 else -panel[feat]
        r = fwd[f"fwd{h}"]
        is_mask = np.asarray(r.index < SPLIT)   # 门4 只在样本内评估，图 C 同步只画样本内
        means = group_means(f, r, is_mask)
        fig.add_trace(go.Bar(
            x=["G1(最低)", "G2", "G3", "G4", "G5(最高)"], y=means,
            name=f"{feat} · {h}日 · {'正' if d > 0 else '反'}",
        ))
    fig.update_layout(
        title="图 C｜头部组合的五分组平均收益（%／期，样本内）——看是否单调",
        xaxis_title="分组", yaxis_title="平均收益 %",
        barmode="group", height=460, template="plotly_white",
        legend=dict(orientation="h", y=-0.18),
    )
    fig.add_hline(y=0, line=dict(color="grey", width=1))
    return fig


def main() -> int:
    csv = DATA_DIR / "scan_results.csv"
    if not csv.exists():
        print(f"缺少 {csv}，请先运行 sector_factor_scan.py")
        return 2

    res = pd.read_csv(csv)
    panel = pd.read_parquet(DATA_DIR / "panel_features.parquet")
    fwd = pd.read_parquet(DATA_DIR / "fwd_returns.parquet")

    passed = res[res["pass_all"].astype(str).str.lower() == "true"]
    pool = pd.concat([passed, res]).drop_duplicates(
        subset=["feature", "horizon", "direction"]).head(TOP_N)
    print(f"检验总数 {len(res)}，通过 {len(passed)}，绘图取样 {len(pool)} 个")

    figs = [
        fig_scatter_is_oos(res),
        fig_cum_ic(panel, fwd, pool),
        fig_groups(panel, fwd, pool),
    ]

    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>行业因子穷举扫描 · 可视化</title>",
        "<style>body{font-family:-apple-system,'Microsoft YaHei',sans-serif;"
        "max-width:1180px;margin:0 auto;padding:24px;color:#222}"
        "h1{font-size:20px}h2{font-size:15px;color:#555;margin-top:28px}"
        ".note{background:#f5f7fa;border-left:3px solid #4a7;padding:10px 14px;"
        "font-size:13px;line-height:1.7;margin:12px 0}</style></head><body>",
        "<h1>行业因子穷举扫描 · 可视化</h1>",
        f"<div class='note'>检验总数 <b>{len(res)}</b>，四道门全过 <b>{len(passed)}</b> 个。"
        "三张图分别回答：有没有东西（A）、信号是否持续（B）、是否单调（C）。"
        "先看图，再看表。</div>",
    ]
    for i, fig in enumerate(figs):
        parts.append(fig.to_html(full_html=False,
                                include_plotlyjs=(True if i == 0 else False)))
    parts.append("</body></html>")

    OUT_HTML.write_text("\n".join(parts), encoding="utf-8")
    print(f"已生成：{OUT_HTML}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
