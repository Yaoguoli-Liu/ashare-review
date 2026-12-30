# -*- coding: utf-8 -*-
"""M-02 交付物：核验图 C 的五根柱子与扫描 CSV 的 gr1..gr5 是否逐位相同。

数据依赖 reports/sector_scan_*/panel_features.parquet 与 fwd_returns.parquet、
scan_results.csv，这些不在仓库里（仓库只存源码与文档）。所以本脚本：

    找到数据目录 → 跑完整核验 → 通过退出 0，不一致退出 1；
    找不到数据目录 → 打印 skip 并退出 0（CI 里不该因为没数据判失败）。

另外附带一个反例演示：同一条 X2 用旧的平均秩分箱会算出什么样（说明为什么必须同源）。

用法：
    python tools/check_viz_bin_consistency.py                # 自动在 reports/ 下找
    python tools/check_viz_bin_consistency.py <数据目录>      # 指定目录
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sector_factor_scan as S   # noqa: E402
import sector_factor_viz as V   # noqa: E402

TOL = 1e-9


def find_data_dir(argv: list[str]) -> Path | None:
    if len(argv) > 1:
        p = Path(argv[1]).resolve()
        return p if (p / "panel_features.parquet").exists() else None
    for base in (ROOT / "reports", Path.cwd() / "reports"):
        if not base.exists():
            continue
        cands = sorted([d for d in base.glob("sector_scan_*")
                        if (d / "panel_features.parquet").exists()])
        if cands:
            return cands[-1]
    return None


def main() -> int:
    d = find_data_dir(sys.argv)
    if d is None:
        print("skip：没找到 panel_features.parquet，本核验需要扫描产物。")
        return 0

    panel = pd.read_parquet(d / "panel_features.parquet")
    fwd = pd.read_parquet(d / "fwd_returns.parquet")
    res = pd.read_csv(d / "scan_results.csv")
    picks = res[res["pass_all"]].copy()

    print(f"数据目录：{d}")
    print(f"四门全过候选：{len(picks)} 个\n")
    print("== A. 图 C（viz.group_means）vs 扫描 gr1..gr5，样本内，应逐位相同 ==")
    ok = True
    for _, row in picks.iterrows():
        feat, h, dr = row["feature"], int(row["horizon"]), int(row["direction"])
        f = panel[feat] if dr > 0 else -panel[feat]
        r = fwd[f"fwd{h}"]
        is_mask = np.asarray(r.index < S.SPLIT)
        viz = V.group_means(f, r, is_mask)
        scan = [float(row[f"gr{g}"]) * 100 for g in range(1, 6)]
        diff = max(abs(a - b) for a, b in zip(viz, scan))
        ok = ok and diff <= TOL
        print(f"{feat} h={h} dir={dr:+d}: 最大差 {diff:.2e} → {'一致' if diff <= TOL else '不一致'}")
        print("  viz :", "  ".join(f"{v:+.4f}" for v in viz))
        print("  scan:", "  ".join(f"{v:+.4f}" for v in scan))

    print("\n== B. 反例：同一条 X2 若用旧的平均秩分箱（图与表就不同源）==")
    for h in (3, 5, 10):
        f = -panel["X2_top10d10"]
        r = fwd[f"fwd{h}"]
        is_mask = np.asarray(r.index < S.SPLIT)
        fr = f.rank(axis=1, na_option="keep")
        cnt = fr.notna().sum(axis=1).replace(0, np.nan)
        q_old = np.ceil(fr.div(cnt, axis=0) * 5).clip(1, 5).where(fr.notna())
        old_is = [float(r.where(q_old == g)[is_mask].mean(axis=1).mean() * 100) for g in range(1, 6)]
        new_is = V.group_means(f, r, is_mask)
        print(f"\nh={h}")
        print("  旧·平均秩·样本内:", "  ".join(f"{v:+.4f}" for v in old_is))
        print("  新·随机并列·样本内:", "  ".join(f"{v:+.4f}" for v in new_is))

    print(f"\n结论：图 C 与扫描分箱 {'完全一致（最大差 ≤ 1e-9）' if ok else '仍不一致'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
