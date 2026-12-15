# -*- coding: utf-8 -*-
"""
当前这轮调整还要多久？—— ^NDX / ^SPX 历史回撤事件的条件统计

思路：
  1. 把收盘价序列切成「回撤事件」：从一个历史最高收盘（ATH）到重新收复该 ATH 的水下期；
  2. 按最终回撤深度分档，统计历史事件「见顶→见底」「见顶→收复前高」的交易日数分布；
  3. 只保留最终深度达到当前回撤幅度的历史事件，并按「首次触及该幅度」对齐，
     看之后还要多少天见底 / 收复前高、还会再跌多深；
  4. 以「已经走到第 N 个交易日」为条件，列出历史中同样还在水下且回撤已达当前幅度的案例；
  5. 形态相似检索：最近 W 个交易日路径 vs 历史窗口（做法参考 scripts/find_spx_analog_periods.py）。

输出：reports/correction_duration/（report.html + png/csv）

注意：历史样本很少、市场制度会变化，本报告只做条件统计，不是预测或投资建议。
"""
import base64
import io
import os
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无界面环境下也能出图
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(script_dir))  # 加入 _util.py 所在目录
import _util

OUTPUT_DIR = os.path.abspath(os.path.join(script_dir, "../../reports/correction_duration"))

INDEXES = [
    {"key": "NDX", "file": "^NDX.csv", "label": "纳斯达克100（^NDX）", "since": "1985-10-01"},
    {"key": "SPX", "file": "^SPX.csv", "label": "标普500（^SPX）", "since": "1950-01-01"},
]
# 回撤深度分档：(下界, 上界, 标签)，深度为负值，含义是 -上界 < 深度 <= -下界
DEPTH_BUCKETS = [(0.05, 0.10, "5~10%"), (0.10, 0.15, "10~15%"),
                 (0.15, 0.20, "15~20%"), (0.20, 1.00, "≥20%")]
ANALOG_WINDOW = 48      # 与当前「见顶后已持续交易日数」一致的匹配窗口
ANALOG_FORWARD = 63     # 相似窗口结束后的观察长度（约 3 个月）
ANALOG_TOP_N = 5


# ---------------------------------------------------------------------------
# 数据与统计
# ---------------------------------------------------------------------------
def load_close(filename, since):
    """读取日收盘价（Close），返回以日期为索引的 float Series"""
    df = _util.load_csv_as_dataframe(filename)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    close = pd.to_numeric(df["Close"], errors="coerce").dropna().astype(float)
    close = close[~close.index.duplicated(keep="last")]
    return close.loc[since:]


def build_episodes(prices):
    """
    按「水下期」切分回撤事件：价格低于此前历史最高（ATH）的连续交易日算一个事件，
    事件结束于重新收复该 ATH 的那一天（若数据末尾仍在水下，则最后一段是进行中的事件）。
    """
    n = len(prices)
    flags = (prices < prices.cummax()).to_numpy()
    rows = []
    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        start = i
        while i < n and flags[i]:
            i += 1
        end = i - 1
        peak_idx = start - 1
        if peak_idx < 0:  # 数据一开始就在水下，无法确定峰值
            continue
        seg = prices.iloc[start:end + 1]
        trough_idx = start + int(np.argmin(seg.to_numpy()))
        recovered = end < n - 1
        rows.append({
            "peak_date": prices.index[peak_idx],
            "peak": float(prices.iloc[peak_idx]),
            "trough_date": prices.index[trough_idx],
            "trough": float(prices.iloc[trough_idx]),
            "depth": float(prices.iloc[trough_idx] / prices.iloc[peak_idx] - 1),
            "to_trough": int(trough_idx - peak_idx),
            "to_recover": float(end + 1 - peak_idx) if recovered else np.nan,
            "recovered": bool(recovered),
            "peak_idx": int(peak_idx),
            "trough_idx": int(trough_idx),
            "end_idx": int(end),
        })
    return pd.DataFrame(rows)


def current_snapshot(prices, episodes):
    """当前状态：最新价、ATH、当前回撤、本轮最深回撤、已持续交易日/自然日"""
    last_date, last = prices.index[-1], float(prices.iloc[-1])
    ath, ath_date = float(prices.max()), prices.idxmax()
    snap = {
        "history_start": prices.index[0],
        "last_date": last_date,
        "last": last,
        "ath": ath,
        "ath_date": ath_date,
        "dd_now": last / ath - 1,
        "ongoing": False,
    }
    ongoing = episodes[~episodes["recovered"]]
    if len(ongoing):
        cur = ongoing.iloc[-1]
        snap.update({
            "ongoing": True,
            "peak_date": cur["peak_date"],
            "peak": cur["peak"],
            "max_dd": cur["depth"],
            "max_dd_date": cur["trough_date"],
            "elapsed": int(len(prices) - 1 - cur["peak_idx"]),
            "elapsed_calendar": int((last_date - cur["peak_date"]).days),
        })
    return snap


def depth_bucket_stats(episodes):
    """不同回撤深度的历史事件统计（只统计已收复的完整事件）"""
    done = episodes[episodes["recovered"]]
    rows = []
    for lo, hi, label in DEPTH_BUCKETS + [(0.05, 1.00, "全部（≥5%）")]:
        sub = done[(done["depth"] <= -lo) & (done["depth"] > -hi)]
        if sub.empty:
            continue
        rows.append({
            "bucket": label,
            "count": int(len(sub)),
            "median_depth": float(sub["depth"].median()),
            "trough_median": float(sub["to_trough"].median()),
            "trough_p25": float(sub["to_trough"].quantile(0.25)),
            "trough_p75": float(sub["to_trough"].quantile(0.75)),
            "recover_median": float(sub["to_recover"].median()),
            "recover_p25": float(sub["to_recover"].quantile(0.25)),
            "recover_p75": float(sub["to_recover"].quantile(0.75)),
            "share_trough_le_21": float((sub["to_trough"] <= 21).mean()),
            "share_trough_le_63": float((sub["to_trough"] <= 63).mean()),
            "share_recover_le_63": float((sub["to_recover"] <= 63).mean()),
            "share_recover_le_126": float((sub["to_recover"] <= 126).mean()),
        })
    return pd.DataFrame(rows)


def first_touch_cases(episodes, prices, depth_now):
    """
    历史上最终深度达到当前回撤幅度（≥ depth_now）的已完成事件：
    找出首次触及该幅度的那一天，统计从那天起还要多少天见底 / 收复前高、还会再跌多深。
    """
    done = episodes[episodes["recovered"]]
    rows = []
    for ep in done.itertuples(index=False):
        if ep.depth > -depth_now:
            continue
        seg = prices.iloc[ep.peak_idx + 1: ep.end_idx + 1]
        rel = (seg / ep.peak - 1).to_numpy()
        hits = np.where(rel <= -depth_now)[0]
        if len(hits) == 0:
            continue
        hit_day = int(hits[0]) + 1
        hit_price = float(prices.iloc[ep.peak_idx + hit_day])
        rows.append({
            "peak_date": ep.peak_date,
            "hit_date": prices.index[ep.peak_idx + hit_day],
            "hit_day": hit_day,
            "final_depth": ep.depth,
            "trough_date": ep.trough_date,
            "to_trough": ep.to_trough,
            "remaining_to_trough": ep.to_trough - hit_day,
            "to_recover": ep.to_recover,
            "remaining_to_recover": ep.to_recover - hit_day,
            "further_drawdown": ep.trough / hit_price - 1,
        })
    return pd.DataFrame(rows)


def at_day_n_cases(episodes, prices, n_days, depth_now):
    """
    已走到第 n_days 个交易日时仍在水下、且当时回撤已经达到当前幅度（≥ depth_now）的
    历史事件（只取已完成的），并列出之后还要多少天见底 / 收复。
    """
    rows = []
    for ep in episodes.itertuples(index=False):
        if not ep.recovered:
            continue
        if ep.end_idx - ep.peak_idx < n_days:  # 第 n_days 天已经收复，不算
            continue
        k = ep.peak_idx + n_days
        dd_at_n = float(prices.iloc[k]) / ep.peak - 1
        if dd_at_n > -depth_now:
            continue
        rows.append({
            "peak_date": ep.peak_date,
            "dd_at_n": dd_at_n,
            "trough_date": ep.trough_date,
            "to_trough": ep.to_trough,
            "remaining_to_trough": max(ep.to_trough - n_days, 0),
            "to_recover": ep.to_recover,
            "remaining_to_recover": ep.to_recover - n_days,
            "final_depth": ep.depth,
        })
    return pd.DataFrame(rows)


def _norm_log_path(prices):
    """起点为 0、窗口内波动率标准化为 1 的累计对数收益路径"""
    lp = np.log(prices.to_numpy() / prices.iloc[0])
    vol = np.std(np.diff(lp), ddof=1)
    return lp / max(vol * np.sqrt(len(lp) - 1), 1e-12)


def find_analogs(prices, window=ANALOG_WINDOW, top_n=ANALOG_TOP_N, forward_days=ANALOG_FORWARD):
    """
    在历史中检索与最近 window 个交易日形态最相似的窗口（非重叠、且其后续 forward_days
    不与当前窗口重叠），返回选中窗口和它们结束后的实际走势。
    """
    target = prices.iloc[-window:]
    target_path = _norm_log_path(target)
    latest_end = len(prices) - 2 * window - forward_days
    rows = []
    for i in range(latest_end + 1):
        candidate = prices.iloc[i:i + window]
        candidate_path = _norm_log_path(candidate)
        corr = float(np.corrcoef(target_path, candidate_path)[0, 1])
        rmse = float(np.sqrt(np.mean((target_path - candidate_path) ** 2)))
        rows.append({
            "start_idx": i,
            "end_idx": i + window - 1,
            "start_date": prices.index[i],
            "end_date": prices.index[i + window - 1],
            "correlation": corr,
            "rmse": rmse,
            "score": 0.6 * (1 - corr) + 0.4 * rmse,
        })
    candidates = pd.DataFrame(rows)

    selected = []
    for _, row in candidates.sort_values("score").iterrows():
        if all(abs(row["start_idx"] - item["start_idx"]) >= window for item in selected):
            selected.append(row.to_dict())
            if len(selected) == top_n:
                break
    sel = pd.DataFrame(selected).sort_values("start_date").reset_index(drop=True)

    paths = {}
    for i, row in sel.iterrows():
        end_idx = int(row["end_idx"])
        future = prices.iloc[end_idx + 1: end_idx + 1 + forward_days]
        rel = (future.to_numpy() / float(prices.iloc[end_idx]) - 1) * 100
        paths[i] = rel
        sel.loc[i, "forward_21d"] = rel[20]
        sel.loc[i, "forward_63d"] = rel[-1]
    return target, sel, paths


# ---------------------------------------------------------------------------
# 绘图（转为 base64 内嵌到 HTML）
# ---------------------------------------------------------------------------
def apply_font():
    """初始化绘图样式；_util.init_plotting() 里的 seaborn 样式会重置字体列表，这里再设回中文字体"""
    _util.init_plotting()
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def plot_current(series_map, snapshots):
    """本轮调整路径：峰值=100 与回撤曲线"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]})
    for key, prices in series_map.items():
        snap = snapshots[key]
        if not snap["ongoing"]:
            continue
        seg = prices.loc[snap["peak_date"]:]
        ax1.plot(seg.index, seg / snap["peak"] * 100, linewidth=1.7,
                 label=f"{key}：{snap['peak_date'].date()} 见顶，当前 {snap['dd_now'] * 100:+.1f}%")
        ax2.plot(seg.index, (seg / snap["peak"] - 1) * 100, linewidth=1.5, label=key)
    ax1.axhline(100, color="gray", ls="--", linewidth=0.8)
    ax1.set_title("本轮调整（从各自的历史最高收盘起，峰值 = 100）")
    ax1.set_ylabel("峰值 = 100")
    ax1.legend(fontsize=8, loc="lower left")
    ax1.grid(alpha=0.3)
    ax2.axhline(0, color="gray", ls="--", linewidth=0.8)
    ax2.set_title("距历史最高收盘的回撤（%）")
    ax2.set_ylabel("回撤 (%)")
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_depth_duration(episodes_map, snapshots):
    """历史回撤事件：最终深度 vs 持续时间（对数坐标）"""
    keys = list(episodes_map.keys())
    fig, axes = plt.subplots(1, len(keys), figsize=(13, 5.2))
    for ax, key in zip(np.atleast_1d(axes), keys):
        done = episodes_map[key][episodes_map[key]["recovered"]]
        ax.scatter(done["depth"] * 100, done["to_trough"], s=22, alpha=0.7,
                   color="#e67e22", label="见顶 → 见底")
        ax.scatter(done["depth"] * 100, done["to_recover"], s=22, alpha=0.55,
                   color="#2980b9", label="见顶 → 收复前高")
        ax.set_yscale("log")
        dd_now = -abs(snapshots[key]["dd_now"]) * 100
        ax.axvline(dd_now, color="#c0392b", ls="--", linewidth=1.2,
                   label=f"本轮当前回撤 {dd_now:.1f}%")
        ax.axhline(snapshots[key]["elapsed"], color="gray", ls=":", linewidth=1.2,
                   label=f"本轮已持续 {snapshots[key]['elapsed']} 天")
        for i, (_, r) in enumerate(done.nlargest(3, "to_recover").iterrows()):
            ax.annotate(r["peak_date"].strftime("%Y-%m"),
                        (r["depth"] * 100, r["to_recover"]), fontsize=7, color="#2980b9",
                        xytext=(-34, 6 + i * 11), textcoords="offset points")  # 错开避免重叠
        ax.set_title(f"{key}：历史回撤事件（{len(done)} 次）")
        ax.set_xlabel("最终回撤深度 (%)")
        ax.set_ylabel("交易日数（对数刻度）")
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_episode_timeline(episodes_map, snapshots, cap=520):
    """历史上「最终深度 ≥ 当前回撤」的事件时间线：见顶 → 见底 → 收复前高"""
    keys = list(episodes_map.keys())
    fig, axes = plt.subplots(len(keys), 1, figsize=(11, 4.8 * len(keys)))
    for ax, key in zip(np.atleast_1d(axes), keys):
        done = episodes_map[key][episodes_map[key]["recovered"]]
        depth_now = abs(snapshots[key]["dd_now"])
        sub = done[done["depth"] <= -depth_now].sort_values("to_recover").reset_index(drop=True)
        y = np.arange(len(sub))
        trough = np.minimum(sub["to_trough"].to_numpy(), cap)
        total = np.minimum(sub["to_recover"].to_numpy(), cap)
        ax.barh(y, trough, color="#e67e22", height=0.62, label="见顶 → 见底")
        ax.barh(y, total - trough, left=trough, color="#95a5a6", height=0.62, label="见底 → 收复前高")
        for yi, rec in enumerate(sub["to_recover"]):
            if rec > cap:
                ax.text(cap * 1.01, yi, f"{int(rec)} 天", va="center", fontsize=7, color="#7f8c8d")
        ax.axvline(snapshots[key]["elapsed"], color="#c0392b", ls="--", linewidth=1.4,
                   label=f"本轮已持续 {snapshots[key]['elapsed']} 个交易日")
        ax.set_yticks(y)
        ax.set_yticklabels([d.strftime("%Y-%m-%d") for d in sub["peak_date"]], fontsize=8)
        ax.set_xlim(0, cap * 1.14)
        ax.set_xlabel(f"见顶后的交易日数（横轴在 {cap} 天处截断，超出的标注真实天数）")
        ax.set_title(f"{key}：历史最终跌幅 ≥ 本轮当前回撤 {depth_now * 100:.1f}% 的调整（{len(sub)} 次）")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_analogs(analog_results):
    """左：最近 W 日路径 vs 历史相似窗口；右：相似窗口结束后 F 日的实际走势"""
    keys = list(analog_results.keys())
    fig, axes = plt.subplots(len(keys), 2, figsize=(13, 4.6 * len(keys)))
    axes = np.atleast_2d(axes)
    horizon = np.arange(1, ANALOG_FORWARD + 1)
    for row, key in enumerate(keys):
        target, sel, paths, prices = analog_results[key]
        ax = axes[row][0]
        ax.plot(np.arange(ANALOG_WINDOW), target.to_numpy() / target.iloc[0] * 100,
                color="black", linewidth=2.4,
                label=f"当前 {target.index[0].date()} ~ {target.index[-1].date()}")
        for i, r in sel.iterrows():
            hist = prices.iloc[int(r["start_idx"]): int(r["end_idx"]) + 1]
            ax.plot(np.arange(ANALOG_WINDOW), hist.to_numpy() / hist.iloc[0] * 100,
                    linewidth=1.2, alpha=0.85,
                    label=f"{r['start_date'].date()} ~ {r['end_date'].date()}  r={r['correlation']:.2f}")
        ax.set_title(f"{key}：最近 {ANALOG_WINDOW} 个交易日 vs 历史相似窗口（起点=100）")
        ax.set_xlabel("窗口内交易日")
        ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.3)

        ax = axes[row][1]
        for i, path in paths.items():
            ax.plot(horizon, path, linewidth=1.1, alpha=0.75,
                    label=f"样本 {sel.loc[i, 'end_date'].date()}")
        median = np.median(np.vstack(list(paths.values())), axis=0)
        ax.plot(horizon, median, color="black", linewidth=2.4, label="中位数")
        ax.axhline(0, color="gray", ls="--", linewidth=0.8)
        ax.set_title(f"{key}：相似窗口结束后 {ANALOG_FORWARD} 个交易日的实际走势（%）")
        ax.set_xlabel("相似窗口结束后的交易日")
        ax.set_ylabel("累计收益 (%)")
        ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig_to_base64(fig)


# ---------------------------------------------------------------------------
# HTML 片段
# ---------------------------------------------------------------------------
def pct_text(value, digits=1):
    """带颜色的百分比文本"""
    color = "#c0392b" if value < 0 else "#1e8449"
    return f'<span style="color:{color};font-weight:600">{value * 100:+.{digits}f}%</span>'


def build_snapshot_table(snapshots):
    names = list(snapshots.keys())
    rows = [
        ("历史数据区间", lambda s: f"{s['history_start'].date()} ~ {s['last_date'].date()}"),
        ("最新收盘", lambda s: f"{s['last']:,.2f}（{s['last_date'].date()}）"),
        ("历史最高收盘（ATH）", lambda s: f"{s['ath']:,.2f}（{s['ath_date'].date()}）"),
        ("当前回撤", lambda s: pct_text(s["dd_now"], 2)),
        ("本轮最深回撤", lambda s: f"{pct_text(s['max_dd'], 2)}（{s['max_dd_date'].date()}）"
                                if s["ongoing"] else "—"),
        ("本轮已持续（交易日）", lambda s: f"{s['elapsed']} 天" if s["ongoing"] else "—"),
        ("本轮已持续（自然日）", lambda s: f"{s['elapsed_calendar']} 天" if s["ongoing"] else "—"),
    ]
    head = "<tr><th style='text-align:left'>指标</th>" + "".join(f"<th>{n}</th>" for n in names) + "</tr>"
    body = ""
    for label, fn in rows:
        body += f"<tr><td style='text-align:left'>{label}</td>" + \
                "".join(f"<td>{fn(snapshots[n])}</td>" for n in names) + "</tr>"
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


def build_bucket_table(df):
    head = ("<tr><th>回撤深度</th><th>次数</th><th>最终深度中位</th>"
            "<th>见顶→见底<br>中位 (P25~P75)</th><th>见顶→收复前高<br>中位 (P25~P75)</th>"
            "<th>见底≤21天</th><th>见底≤63天</th><th>63天内收复</th><th>126天内收复</th></tr>")
    body = ""
    for r in df.itertuples(index=False):
        body += (f"<tr><td><b>{r.bucket}</b></td><td>{r.count}</td><td>{r.median_depth * 100:.1f}%</td>"
                 f"<td>{r.trough_median:.0f} ({r.trough_p25:.0f}~{r.trough_p75:.0f})</td>"
                 f"<td>{r.recover_median:.0f} ({r.recover_p25:.0f}~{r.recover_p75:.0f})</td>"
                 f"<td>{r.share_trough_le_21:.0%}</td><td>{r.share_trough_le_63:.0%}</td>"
                 f"<td>{r.share_recover_le_63:.0%}</td><td>{r.share_recover_le_126:.0%}</td></tr>")
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


def build_cases_table(sub):
    head = ("<tr><th>见顶日期</th><th>谷底日期</th><th>最终跌幅</th>"
            "<th>见顶→见底（交易日）</th><th>见顶→收复前高（交易日）</th></tr>")
    body = ""
    for r in sub.itertuples(index=False):
        body += (f"<tr><td>{r.peak_date.date()}</td><td>{r.trough_date.date()}</td>"
                 f"<td>{pct_text(r.depth, 1)}</td><td>{r.to_trough:.0f}</td>"
                 f"<td>{r.to_recover:.0f}</td></tr>")
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


def _median_iqr(series):
    """中位数 (P25~P75) 文本"""
    return f"{series.median():.0f}（{series.quantile(0.25):.0f}~{series.quantile(0.75):.0f}）"


def build_first_touch_table(ft_map):
    names = list(ft_map.keys())
    rows = [
        ("样本数（历史上最终跌幅 ≥ 当前）", lambda f: f"{len(f)}"),
        ("首次触及日距见顶（中位，交易日）", lambda f: _median_iqr(f["hit_day"])),
        ("之后还要多久见底（中位，交易日）", lambda f: _median_iqr(f["remaining_to_trough"])),
        ("之后还要多久收复前高（中位，交易日）", lambda f: _median_iqr(f["remaining_to_recover"])),
        ("从触及点起还会再跌（中位）", lambda f: (
            f"{f['further_drawdown'].median() * 100:.1f}%"
            f"（{f['further_drawdown'].quantile(0.25) * 100:.1f}%~"
            f"{f['further_drawdown'].quantile(0.75) * 100:.1f}%）")),
    ]
    head = "<tr><th style='text-align:left'>指标</th>" + "".join(f"<th>{n}</th>" for n in names) + "</tr>"
    body = ""
    for label, fn in rows:
        body += f"<tr><td style='text-align:left'>{label}</td>" + \
                "".join(f"<td>{fn(ft_map[n])}</td>" for n in names) + "</tr>"
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


def build_dayn_table(cases, n_days):
    head = (f"<tr><th>见顶日期</th><th>第 {n_days} 天时的回撤</th><th>谷底日期</th>"
            "<th>还需见底（交易日）</th><th>还需收复前高（交易日）</th><th>最终跌幅</th></tr>")
    body = ""
    for r in cases.itertuples(index=False):
        body += (f"<tr><td>{r.peak_date.date()}</td><td>{pct_text(r.dd_at_n, 1)}</td>"
                 f"<td>{r.trough_date.date()}</td><td>{r.remaining_to_trough:.0f}</td>"
                 f"<td>{r.remaining_to_recover:.0f}</td><td>{pct_text(r.final_depth, 1)}</td></tr>")
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


def build_analog_table(sel):
    head = ("<tr><th>#</th><th>相似窗口</th><th>相关系数</th><th>RMSE</th>"
            "<th>窗口后 21 日</th><th>窗口后 63 日</th></tr>")
    body = ""
    for i, r in sel.iterrows():
        body += (f"<tr><td>{i + 1}</td>"
                 f"<td>{r['start_date'].date()} ~ {r['end_date'].date()}</td>"
                 f"<td>{r['correlation']:.3f}</td><td>{r['rmse']:.3f}</td>"
                 f"<td>{pct_text(r['forward_21d'] / 100, 1)}</td>"
                 f"<td>{pct_text(r['forward_63d'] / 100, 1)}</td></tr>")
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


def trading_days_text(days):
    """把交易日数换算成周/月的口语描述"""
    if days <= 0:
        return "0 个交易日"
    if days < 21:
        return f"{days:.0f} 个交易日（约 {days / 5:.1f} 周）"
    return f"{days:.0f} 个交易日（约 {days / 21:.1f} 个月）"


def build_summary_lines(key, snap, depth_now, sub, ft, dayn, sel, cur_hit_day, fwd_stats):
    """单个指数的结论文字（HTML 片段列表）"""
    elapsed = snap["elapsed"]
    lines = []
    lines.append(
        f"<b>当前</b>：{key} 自 {snap['peak_date'].date()} 的 {snap['peak']:,.0f} 见顶后已走过 "
        f"<b>{elapsed}</b> 个交易日（{snap['elapsed_calendar']} 个自然日），最新收盘 {snap['last']:,.0f}，"
        f"回撤 <b>{snap['dd_now'] * 100:+.2f}%</b>；本轮最深 {snap['max_dd'] * 100:+.2f}%"
        f"（{snap['max_dd_date'].date()}）。")

    lines.append(
        f"<b>历史同深度样本</b>：{key} 历史（{snap['history_start'].date()} 起）最终跌幅 ≥ "
        f"{depth_now * 100:.1f}% 的完整调整共 <b>{len(sub)}</b> 次，见顶→见底中位 "
        f"<b>{sub['to_trough'].median():.0f}</b> 个交易日（{sub['to_trough'].quantile(0.25):.0f}~"
        f"{sub['to_trough'].quantile(0.75):.0f}），见顶→收复前高中位 "
        f"<b>{sub['to_recover'].median():.0f}</b> 个交易日（{sub['to_recover'].quantile(0.25):.0f}~"
        f"{sub['to_recover'].quantile(0.75):.0f}）。")

    remain_trough = sub["to_trough"].median() - elapsed
    remain_recover = sub["to_recover"].median() - elapsed
    done_share = float((sub["to_trough"] <= elapsed).mean())
    rec_share = float((sub["to_recover"] <= elapsed).mean())
    lines.append(
        f"<b>按中位外推</b>：以本轮已走过 {elapsed} 个交易日计，距见底还需 "
        f"{trading_days_text(remain_trough)}，距收复前高还需 {trading_days_text(remain_recover)}。"
        f"历史同类样本中，{done_share:.0%} 在见顶后 {elapsed} 天内已经见底、{rec_share:.0%} 在这段时间内已收复前高。")

    lines.append(
        f"<b>换一种对齐</b>：从「首次触及 {depth_now * 100:.1f}% 跌幅」那天算起（历史 {len(ft)} 次，"
        f"首次触及中位发生在见顶后 {ft['hit_day'].median():.0f} 天；本轮首次触及发生在第 {cur_hit_day} 天）："
        f"之后中位还要 <b>{ft['remaining_to_trough'].median():.0f}</b> 个交易日见底、"
        f"<b>{ft['remaining_to_recover'].median():.0f}</b> 个交易日收复前高，"
        f"从触及点起中位还会再跌 <b>{abs(ft['further_drawdown'].median()) * 100:.1f}%</b>。")

    if len(dayn):
        cases_txt = "；".join(
            f"{r.peak_date.date()}（当时 {r.dd_at_n * 100:.1f}%，还需见底 {r.remaining_to_trough:.0f} 天 / "
            f"收复 {r.remaining_to_recover:.0f} 天，最终 {r.final_depth * 100:.1f}%）"
            for r in dayn.itertuples(index=False))
        lines.append(
            f"<b>最贴近当前时点的条件</b>（第 {elapsed} 天仍在水下且回撤已达 {depth_now * 100:.1f}%）：历史只有 "
            f"<b>{len(dayn)}</b> 个案例 —— {cases_txt}。")
    else:
        lines.append(
            f"<b>最贴近当前时点的条件</b>（第 {elapsed} 天仍在水下且回撤已达 {depth_now * 100:.1f}%）："
            f"历史上没有符合条件的已完成案例。")

    lines.append(
        f"<b>形态相似</b>：最近 {ANALOG_WINDOW} 个交易日与 {len(sel)} 段历史窗口最相似；这些窗口结束后 "
        f"{ANALOG_FORWARD} 个交易日的中位收益 <b>{fwd_stats['median']:+.1f}%</b>"
        f"（最差 {fwd_stats['min']:+.1f}%，最好 {fwd_stats['max']:+.1f}%）。")
    return lines


# ---------------------------------------------------------------------------
# HTML 报告
# ---------------------------------------------------------------------------
def build_html(end_date, generated_at, lead, cards, conclusion_html, dayn_note):
    cards_html = ""
    for title, body in cards:
        cards_html += f"""
  <div class="card">
    <h2>{title}</h2>
    {body}
  </div>
"""
    conclusion_html = conclusion_html.replace("\n", "<br>\n      ")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>^NDX / ^SPX：这轮调整还要多久？- {end_date}</title>
<style>
  body {{ font-family: "Microsoft YaHei","PingFang SC","Segoe UI",sans-serif;
        background:#f4f6f8; margin:0; color:#2c3e50; }}
  .wrap {{ max-width:1120px; margin:0 auto; padding:24px; }}
  h1 {{ color:#1a1a2e; border-bottom:3px solid #3498db; padding-bottom:10px; font-size:26px; }}
  h2 {{ color:#34495e; margin-top:8px; font-size:19px; }}
  .card {{ background:#fff; border-radius:10px; padding:20px 24px;
          box-shadow:0 2px 8px rgba(0,0,0,.08); margin:18px 0; }}
  .asof {{ color:#7f8c8d; font-size:14px; margin-top:-6px; }}
  table {{ border-collapse:collapse; width:100%; background:#fff;
          border-radius:8px; overflow:hidden; margin:6px 0 10px; }}
  th,td {{ border:1px solid #ecf0f1; padding:8px 10px; text-align:center; font-size:13.5px; }}
  th {{ background:#3498db; color:#fff; font-weight:600; }}
  tr:nth-child(even) {{ background:#f8fafb; }}
  .note {{ line-height:2.0; color:#34495e; }}
  .lead {{ font-size:15px; color:#1a1a2e; background:#eef6fd; border-left:4px solid #3498db;
          padding:10px 14px; border-radius:6px; margin:14px 0 6px; }}
  .legend {{ color:#7f8c8d; font-size:13px; }}
  img {{ max-width:100%; border-radius:8px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>📉 ^NDX / ^SPX：这轮调整还要多久？—— 历史回撤事件统计</h1>
  <p class="asof">数据截至 <b>{end_date}</b> ｜ 口径：日收盘价 ｜ 生成时间 {generated_at} ｜
     数据来源：Yahoo 原历史 + Sina 日线续尾（见文末说明）</p>
  <p class="lead">{lead}</p>
{cards_html}
  <div class="card">
    <h2>⑦ 综合结论</h2>
    <p class="note">
      {conclusion_html}
    </p>
  </div>
  <div class="card">
    <h2>数据说明与局限</h2>
    <p class="note">
      1. <b>回撤事件的定义</b>：收盘价低于此前历史最高收盘（ATH）的连续交易日为一个「水下期」；
         事件的「谷底」是该期间收盘最低点，「收复」是收盘价重新回到该 ATH 的那一天。<br>
      2. <b>只统计已收复的完整事件</b>；进行中的本轮单独作为当前状态处理，不混进历史样本。<br>
      3. <b>样本很少</b>：NDX 只有 1985 年 10 月起的日线，SPX 取 1950 年以后；条件越严格样本越少
         （「已到当前第 N 个交易日 + 回撤已达当前跌幅」这一档：{dayn_note}），个别案例即可改变中位数。<br>
      4. <b>同深度样本天然偏向大调整</b>：要求「最终跌幅 ≥ 当前回撤」意味着样本里必然包含更多熊市，
         因此见底/收复的中位时间偏长。<br>
      5. <b>形态相似度</b>用波动率标准化的累计对数收益路径计算相关系数与 RMSE；
         历史不会简单重复。本报告只做历史条件统计，不构成预测或投资建议。
    </p>
  </div>
</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    apply_font()
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    keys = [cfg["key"] for cfg in INDEXES]
    label_map = {cfg["key"]: cfg["label"] for cfg in INDEXES}
    series_map, episodes_map, snapshots, bucket_map = {}, {}, {}, {}
    ft_map, dayn_map, sel_map, analog_results = {}, {}, {}, {}
    cur_hit_map, fwd_stats_map = {}, {}

    # 1) 逐个指数：当前状态 + 历史回撤事件 + 条件统计 + 形态相似
    for cfg in INDEXES:
        key = cfg["key"]
        prices = load_close(cfg["file"], cfg["since"])
        episodes = build_episodes(prices)
        snap = current_snapshot(prices, episodes)
        depth_now = abs(snap["dd_now"])
        target, sel, paths = find_analogs(prices)

        seg_now = prices.loc[snap["peak_date"]:]
        rel_now = (seg_now / snap["peak"] - 1).to_numpy()
        hits = np.where(rel_now <= -depth_now)[0]
        cur_hit_day = int(hits[0]) if len(hits) else int(np.argmin(rel_now))

        fwd = np.array([paths[i][-1] for i in paths])
        series_map[key] = prices
        episodes_map[key] = episodes
        snapshots[key] = snap
        bucket_map[key] = depth_bucket_stats(episodes)
        ft_map[key] = first_touch_cases(episodes, prices, depth_now)
        dayn_map[key] = at_day_n_cases(episodes, prices, snap["elapsed"], depth_now)
        sel_map[key] = sel
        analog_results[key] = (target, sel, paths, prices)
        cur_hit_map[key] = cur_hit_day
        fwd_stats_map[key] = {"median": float(np.median(fwd)),
                              "min": float(fwd.min()), "max": float(fwd.max())}

    # 2) 出图
    fig_current = plot_current(series_map, snapshots)
    fig_duration = plot_depth_duration(episodes_map, snapshots)
    fig_timeline = plot_episode_timeline(episodes_map, snapshots)
    fig_analog = plot_analogs(analog_results)
    for name, b64 in [("current_correction.png", fig_current),
                      ("depth_vs_duration.png", fig_duration),
                      ("same_depth_timeline.png", fig_timeline),
                      ("analog_windows.png", fig_analog)]:
        with open(os.path.join(OUTPUT_DIR, name), "wb") as f:
            f.write(base64.b64decode(b64))

    # 3) 导出表格
    def _save(df, name):
        df.to_csv(os.path.join(OUTPUT_DIR, name), index=False,
                  encoding="utf-8-sig", date_format="%Y-%m-%d")

    episodes_out = pd.concat([
        episodes_map[k].assign(index=k)[["index", "peak_date", "trough_date", "depth",
                                         "to_trough", "to_recover", "recovered"]]
        for k in keys], ignore_index=True)
    _save(episodes_out, "episodes.csv")

    for map_, cols, name in [
        (bucket_map, None, "depth_bucket_stats.csv"),
        (ft_map, None, "first_touch_cases.csv"),
        (dayn_map, None, "day_n_cases.csv"),
    ]:
        frames = []
        for k in keys:
            df = map_[k].copy()
            if df.empty:
                continue
            df.insert(0, "index", k)
            frames.append(df[cols] if cols else df)
        if frames:
            _save(pd.concat(frames, ignore_index=True), name)

    analog_out = pd.concat([
        sel_map[k].assign(index=k)[["index", "start_date", "end_date", "correlation",
                                    "rmse", "score", "forward_21d", "forward_63d"]]
        for k in keys], ignore_index=True)
    _save(analog_out, "analog_windows.csv")

    # 4) 控制台摘要
    summary_lines = {}
    for k in keys:
        done = episodes_map[k][episodes_map[k]["recovered"]]
        sub = done[done["depth"] <= -abs(snapshots[k]["dd_now"])]
        summary_lines[k] = build_summary_lines(
            k, snapshots[k], abs(snapshots[k]["dd_now"]), sub,
            ft_map[k], dayn_map[k], sel_map[k], cur_hit_map[k], fwd_stats_map[k])

    print(f"数据截至: {snapshots[keys[0]]['last_date'].date()}")
    for k in keys:
        print(f"\n=== {label_map[k]} ===")
        for line in summary_lines[k]:
            print(" - " + re.sub(r"<[^>]+>", "", line))

    # 5) 组装 HTML 报告
    end_date = snapshots[keys[0]]["last_date"].date()
    now_bits, med_bits, remain_bits = [], [], []
    for k in keys:
        s = snapshots[k]
        done = episodes_map[k][episodes_map[k]["recovered"]]
        sub = done[done["depth"] <= -abs(s["dd_now"])]
        t_med, r_med = sub["to_trough"].median(), sub["to_recover"].median()
        now_bits.append(
            f"{k} 自 {s['peak_date'].date()} 的 {s['peak']:,.0f} 见顶后已走过 {s['elapsed']} 个交易日，"
            f"当前回撤 {s['dd_now'] * 100:+.1f}%（本轮最深 {s['max_dd'] * 100:+.1f}%）")
        med_bits.append(f"{k} 见底中位 {t_med:.0f} 天 / 收复前高中位 {r_med:.0f} 天")
        remain_bits.append(f"{k} 距见底约 {t_med - s['elapsed']:.0f} 个交易日、"
                           f"距收复约 {r_med - s['elapsed']:.0f} 个交易日")
    lead = ("截至 {d}：{now}。历史上最终跌幅达到本轮水平（≥ 当前回撤）的调整，{med}（单位：交易日）。"
            "若只按中位数外推：{remain}。但这类样本天然包含大熊市，且分布明显双峰"
            "（急跌型几周见底、慢熊型拖 1~2 年），只能当条件分布看，不宜当作时点预测。").format(
        d=end_date, now="；".join(now_bits), med="；".join(med_bits), remain="；".join(remain_bits))

    cards = []
    cards.append(("① 当前状态",
                  build_snapshot_table(snapshots) +
                  '<p class="legend">回撤 = 最新收盘 / 历史最高收盘 - 1；本轮最深回撤取本轮水下期内的最低收盘。</p>'
                  f'<img src="data:image/png;base64,{fig_current}" alt="本轮调整路径">'))

    bucket_parts = "".join(f"<h3>{label_map[k]}</h3>" + build_bucket_table(bucket_map[k])
                           for k in keys)
    cards.append(("② 历史回撤事件：不同深度的持续时间",
                  bucket_parts +
                  '<p class="legend">只统计已收复的完整事件，时间单位为交易日。「见顶→见底」= 从 ATH 到水下期最低收盘的天数，'
                  '「见顶→收复前高」= 从 ATH 到收盘重回该 ATH 的天数。</p>' +
                  f'<img src="data:image/png;base64,{fig_duration}" alt="深度 vs 持续时间">'))

    timeline_parts = ""
    for k in keys:
        done = episodes_map[k][episodes_map[k]["recovered"]]
        depth_now = abs(snapshots[k]["dd_now"])
        cases = done[done["depth"] <= -depth_now]
        timeline_parts += (f"<h3>{label_map[k]}：最终跌幅 ≥ {depth_now * 100:.1f}% 的历史调整"
                           f"（{len(cases)} 次）</h3>" + build_cases_table(cases))
    cards.append(("③ 同深度历史案例的时间线",
                  f'<img src="data:image/png;base64,{fig_timeline}" alt="同深度案例时间线">' +
                  timeline_parts +
                  '<p class="legend">条形长度按交易日；红色虚线为本轮已走过的交易日数；'
                  '横轴在 520 天处截断，更长的案例标注真实天数。</p>'))

    cards.append(("④ 换个对齐：从「首次触及本轮跌幅」那天算起",
                  build_first_touch_table(ft_map) +
                  '<p class="legend">历史样本 = 最终跌幅 ≥ 本轮当前回撤的完整事件；'
                  '「之后还要多久」从首次触及该跌幅的那一天起算。</p>'))

    dayn_parts = ""
    for k in keys:
        cases = dayn_map[k]
        if len(cases):
            dayn_parts += (f"<h3>{label_map[k]}（{len(cases)} 个案例）</h3>" +
                           build_dayn_table(cases, snapshots[k]["elapsed"]))
        else:
            dayn_parts += f"<h3>{label_map[k]}</h3><p class='legend'>无符合条件的已完成历史案例。</p>"
    cards.append((f"⑤ 已走到第 {snapshots[keys[0]]['elapsed']} 个交易日：历史同类案例",
                  dayn_parts +
                  '<p class="legend">条件：见顶后第 N 个交易日仍在水下（未收复 ATH），且当时回撤已达到本轮当前回撤幅度；'
                  '只列已完成的案例。</p>'))

    analog_parts = "".join(f"<h3>{label_map[k]}</h3>" + build_analog_table(sel_map[k])
                           for k in keys)
    cards.append((f"⑥ 形态相似的最近 {ANALOG_WINDOW} 个交易日窗口",
                  f'<img src="data:image/png;base64,{fig_analog}" alt="相似窗口与后续路径">' +
                  analog_parts +
                  '<p class="legend">相似度 = 波动率标准化的累计对数收益路径（相关性与 RMSE 加权）；'
                  f'右侧为各相似窗口结束后 {ANALOG_FORWARD} 个交易日的实际累计收益。</p>'))

    conclusion_html = "\n".join(
        f"<b>【{label_map[k]}】</b>" + "<br>".join(summary_lines[k]) for k in keys)
    dayn_note = "、".join(f"{k} {len(dayn_map[k])} 个" for k in keys)

    html = build_html(end_date, generated_at, lead, cards, conclusion_html, dayn_note)
    path = os.path.join(OUTPUT_DIR, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print("\n报告已生成:", path)
    print("输出目录:", OUTPUT_DIR)


if __name__ == "__main__":
    main()







