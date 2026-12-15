# -*- coding: utf-8 -*-
"""
^NDX / ^SPX：这轮调整还要多久？—— 历史「快速同深度」案例对照

做法：
  1. 把收盘价序列切成「回撤事件」：从历史最高收盘（ATH）到重新收复该 ATH 的一段水下期；
  2. 本轮状态：当前回撤幅度 d、已持续交易日数 n（= 见顶后的第 n 个交易日）；
  3. 找历史上「快速同深度」的完整事件：最终跌幅 ≥ d，且首次触及 d 的用时 ≤ n；
  4. 每个案例画一条「峰值起的回撤曲线」（叠加本轮路径），并列出见底 / 收复前高的时点与第 n 天的状态。

输出：reports/correction_duration/report.html（自包含，图表 base64 内嵌）

注意：历史样本很少、市场制度会变化，本报告只做条件统计，不是预测或投资建议。
"""
import base64
import io
import os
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
CHART_DAYS = 520  # 案例图横轴上限（见顶后的交易日数）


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
    按「水下期」切分回撤事件：收盘价低于此前历史最高（ATH）的连续交易日算一个事件，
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
    }
    ongoing = episodes[~episodes["recovered"]]
    if len(ongoing):
        cur = ongoing.iloc[-1]
        snap.update({
            "peak_date": cur["peak_date"],
            "peak": cur["peak"],
            "max_dd": cur["depth"],
            "max_dd_date": cur["trough_date"],
            "elapsed": int(len(prices) - 1 - cur["peak_idx"]),
            "elapsed_calendar": int((last_date - cur["peak_date"]).days),
        })
    return snap


def fast_similar_cases(episodes, prices, depth_now, elapsed):
    """
    历史上「快速同深度」的完整事件：
    最终跌幅 ≥ 本轮当前回撤 depth_now，且从见顶算起首次触及 depth_now 的用时 ≤ 本轮已持续天数 elapsed。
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
        if hit_day > elapsed:  # 比本轮跌到同样幅度更慢，不算「快速」
            continue
        dd_at_elapsed = (float(prices.iloc[ep.peak_idx + elapsed]) / ep.peak - 1
                         if ep.end_idx - ep.peak_idx >= elapsed else np.nan)
        rows.append({
            "peak_date": ep.peak_date,
            "peak_idx": ep.peak_idx,
            "peak": ep.peak,
            "hit_day": hit_day,
            "hit_date": prices.index[ep.peak_idx + hit_day],
            "final_depth": ep.depth,
            "trough_date": ep.trough_date,
            "to_trough": ep.to_trough,
            "to_recover": ep.to_recover,
            "remaining_to_trough": max(ep.to_trough - elapsed, 0),
            "remaining_to_recover": ep.to_recover - elapsed,
            "dd_at_elapsed": dd_at_elapsed,
        })
    return pd.DataFrame(rows).sort_values("peak_date").reset_index(drop=True)


def current_drawdown_path(prices, snapshot):
    """本轮从见顶起的回撤路径（%），索引=见顶后的交易日数"""
    seg = prices.loc[snapshot["peak_date"]:]
    return (seg.to_numpy() / snapshot["peak"] - 1) * 100


# ---------------------------------------------------------------------------
# 绘图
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


def plot_fast_cases(prices, cases, current_path, elapsed, title, max_days=CHART_DAYS, ncols=3):
    """每个历史案例一个小图：见顶后回撤曲线，叠加本轮路径（黑色）"""
    from matplotlib.lines import Line2D

    n = max(len(cases), 1)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.0 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    lows = [float(np.min(current_path))]
    for i, ax in enumerate(axes.flat):
        if i >= len(cases):
            ax.axis("off")
            continue
        c = cases.iloc[i]
        peak_idx = int(c["peak_idx"])
        end = peak_idx + 1 + min(int(round(c["to_recover"])), max_days)
        seg = prices.iloc[peak_idx:end]
        dd = (seg.to_numpy() / c["peak"] - 1) * 100
        lows.append(float(dd.min()))
        ax.plot(np.arange(len(dd)), dd, color="#2b7bba", lw=1.6)
        ax.axhline(0, color="#95a5a6", ls="--", lw=0.7)
        ax.axvline(elapsed, color="#c0392b", ls=":", lw=1.0)
        ax.plot(np.arange(len(current_path)), current_path, color="black", lw=2.0, alpha=0.85)
        trough_x = int(c["to_trough"])
        if trough_x < len(dd):  # 谷底在横轴范围内才标注（超出的在图题里给天数）
            ax.scatter([trough_x], [dd[trough_x]], s=24, color="#e67e22", zorder=5)
        if c["to_recover"] <= max_days:
            ax.scatter([c["to_recover"]], [0], s=24, color="#1e8449", zorder=5)
        ax.set_title(f"{c['peak_date'].date()} 见顶｜最终 {c['final_depth'] * 100:.0f}%｜"
                     f"见底 {c['to_trough']:.0f} 天 / 收复 {c['to_recover']:.0f} 天", fontsize=9)
        ax.grid(alpha=0.25)

    low = min(lows)
    for ax in axes.flat:
        if ax.axison:
            ax.set_ylim(max(low * 1.06, -95), 4)
    for ax in axes[-1, :]:
        if ax.axison:
            ax.set_xlabel("见顶后的交易日", fontsize=8)
    for ax in axes[:, 0]:
        if ax.axison:
            ax.set_ylabel("距峰值回撤（%）", fontsize=8)

    proxies = [
        Line2D([], [], color="#2b7bba", lw=1.6, label="历史案例"),
        Line2D([], [], color="black", lw=2.0, label=f"本轮（已 {elapsed} 天）"),
        Line2D([], [], color="#c0392b", ls=":", lw=1.0, label="本轮时点"),
        Line2D([], [], color="#e67e22", marker="o", ls="", label="见底"),
        Line2D([], [], color="#1e8449", marker="o", ls="", label="收复前高"),
    ]
    axes[0, 0].legend(handles=proxies, fontsize=6.5, loc="best", framealpha=0.85)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig_to_base64(fig)


# ---------------------------------------------------------------------------
# HTML 片段
# ---------------------------------------------------------------------------
CSS = """
* { box-sizing: border-box; }
body { margin: 0; font-family: "Microsoft YaHei","PingFang SC","Segoe UI",sans-serif;
       background: #eef2f7; color: #1f2937; }
.hero { background: linear-gradient(135deg, #0f2742 0%, #1e4d7b 60%, #2b7bba 100%);
        color: #fff; padding: 38px 20px 40px; }
.hero .inner { max-width: 1100px; margin: 0 auto; }
.hero h1 { margin: 0 0 6px; font-size: 30px; letter-spacing: 1px; }
.hero .meta { font-size: 13px; color: #b9d4e9; margin: 0 0 18px; }
.verdict { background: rgba(255,255,255,.13); border-left: 4px solid #f6c343;
           border-radius: 10px; padding: 14px 18px; font-size: 16.5px; line-height: 1.75; }
.verdict b { color: #ffd75e; }
.wrap { max-width: 1100px; margin: 0 auto; padding: 22px 20px 48px; }
.cards { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.card { background: #fff; border-radius: 14px; box-shadow: 0 6px 18px rgba(15,39,66,.10); padding: 18px 20px; }
.card h2 { margin: 0 0 4px; font-size: 18px; color: #0f2742; }
.card .sub { margin: 0 0 12px; font-size: 12.5px; color: #6b7280; }
.stat-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.stat { background: #f6f9fc; border-radius: 10px; padding: 9px 12px; }
.stat .v { font-size: 23px; font-weight: 700; color: #0f2742; line-height: 1.25; }
.stat .v.red { color: #c0392b; }
.stat .k { font-size: 12px; color: #6b7280; margin-top: 2px; }
.card p.small { font-size: 12.5px; color: #4b5563; line-height: 1.8; margin: 12px 0 0; }
section { background: #fff; border-radius: 14px; box-shadow: 0 6px 18px rgba(15,39,66,.10);
          padding: 20px 22px; margin-top: 18px; }
section h2 { margin: 0 0 4px; font-size: 19px; color: #0f2742; }
section .legend { font-size: 12.5px; color: #6b7280; margin: 2px 0 12px; line-height: 1.7; }
img { max-width: 100%; border-radius: 10px; display: block; }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin: 8px 0 2px; }
th, td { border: 1px solid #e5eaf1; padding: 7px 9px; text-align: center; }
th { background: #1e4d7b; color: #fff; font-weight: 600; font-size: 12.5px; }
tr:nth-child(even) td { background: #f8fafc; }
.badge { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }
.badge.red { background: #fdecea; color: #c0392b; }
.badge.green { background: #e8f6ee; color: #1e8449; }
.badge.amber { background: #fef5e7; color: #b9770e; }
.chips { margin: 6px 0 10px; }
.chip { display: inline-block; background: #eef4fb; color: #1e4d7b; border-radius: 999px;
        padding: 4px 12px; font-size: 12.5px; margin: 0 6px 6px 0; }
.notes { margin-top: 18px; font-size: 12.5px; color: #596273; line-height: 1.9;
         background: #f8fafc; border-radius: 12px; padding: 14px 18px; }
@media (max-width: 760px) { .cards { grid-template-columns: 1fr; } }
"""


def pct_text(value, digits=1):
    color = "#c0392b" if value < 0 else "#1e8449"
    return f'<span style="color:{color};font-weight:700">{value * 100:+.{digits}f}%</span>'


def trading_days_text(days):
    """把交易日数换算成周/月的口语描述"""
    if days <= 0:
        return "0 个交易日"
    if days < 21:
        return f"{days:.0f} 个交易日（约 {days / 5:.1f} 周）"
    return f"{days:.0f} 个交易日（约 {days / 21:.1f} 个月）"


def case_status(r, elapsed):
    """历史案例走到第 elapsed 天时的状态"""
    if pd.isna(r.dd_at_elapsed):
        return f'<span class="badge green">已收复（第 {r.to_recover:.0f} 天）</span>'
    if r.to_trough <= elapsed:
        return (f'<span class="badge amber">已见底</span> '
                f'收复还需 {r.remaining_to_recover:.0f} 天')
    return (f'<span class="badge red">水下 {r.dd_at_elapsed * 100:.1f}%</span> '
            f'见底还需 {r.remaining_to_trough:.0f} 天 / 收复还需 {r.remaining_to_recover:.0f} 天')


def build_cases_table(cases, elapsed):
    head = (f"<tr><th>见顶日期</th><th>首次触及本轮跌幅</th><th>最终跌幅</th>"
            f"<th>见底</th><th>收复前高</th><th>第 {elapsed} 天时的状态</th></tr>")
    body = ""
    for r in cases.itertuples(index=False):
        body += (f"<tr><td>{r.peak_date.date()}</td>"
                 f"<td>第 {r.hit_day} 天（{r.hit_date.date()}）</td>"
                 f"<td>{pct_text(r.final_depth, 1)}</td>"
                 f"<td>第 {r.to_trough} 天（{r.trough_date.date()}）</td>"
                 f"<td>第 {r.to_recover:.0f} 天</td>"
                 f"<td style='text-align:left'>{case_status(r, elapsed)}</td></tr>")
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


def build_index_card(label, snap, sub, cases, elapsed):
    t_med, r_med = sub["to_trough"].median(), sub["to_recover"].median()
    bottomed = int((cases["to_trough"] <= elapsed).sum())
    recovered = int((cases["to_recover"] <= elapsed).sum())
    return f"""
    <div class="card">
      <h2>{label} <span style="color:#c0392b">当前 {snap['dd_now'] * 100:+.2f}%</span></h2>
      <p class="sub">{snap['peak_date'].date()} 见顶（{snap['peak']:,.0f}）→ 最新 {snap['last']:,.0f}
         （{snap['last_date'].date()}），已走过 {elapsed} 个交易日</p>
      <div class="stat-row">
        <div class="stat"><div class="v red">{snap['dd_now'] * 100:.2f}%</div><div class="k">当前回撤</div></div>
        <div class="stat"><div class="v red">{snap['max_dd'] * 100:.2f}%</div><div class="k">本轮最深（{snap['max_dd_date'].date()}）</div></div>
        <div class="stat"><div class="v">{elapsed} 天</div><div class="k">本轮已持续（交易日）</div></div>
        <div class="stat"><div class="v">{len(cases)} 次</div><div class="k">历史「快速同深度」案例</div></div>
        <div class="stat"><div class="v">{t_med:.0f} 天</div><div class="k">同深度见底中位（历史 {len(sub)} 次）</div></div>
        <div class="stat"><div class="v">{r_med:.0f} 天</div><div class="k">同深度收复前高中位</div></div>
      </div>
      <p class="small">按中位：距见底还需 <b>{trading_days_text(t_med - elapsed)}</b>，距收复前高还需
        <b>{trading_days_text(r_med - elapsed)}</b>。<br>
        快速案例 {len(cases)} 个里，{bottomed} 个在第 {elapsed} 天前已见底、{recovered} 个已收复前高。</p>
    </div>"""


def build_html(end_date, generated_at, verdict, cards_html, sections_html, notes_html):
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>^NDX / ^SPX 这轮调整还要多久？- {end_date}</title>
<style>{CSS}</style>
</head>
<body>
<header class="hero">
  <div class="inner">
    <h1>📉 这轮调整还要多久？</h1>
    <p class="meta">^NDX 与 ^SPX · 历史「快速同深度」案例对照 ｜ 数据截至 {end_date} ｜ 生成时间 {generated_at}</p>
    <div class="verdict">{verdict}</div>
  </div>
</header>
<div class="wrap">
  <div class="cards">{cards_html}
  </div>
{sections_html}
  {notes_html}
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

    results = {}
    for cfg in INDEXES:
        key = cfg["key"]
        prices = load_close(cfg["file"], cfg["since"])
        episodes = build_episodes(prices)
        snap = current_snapshot(prices, episodes)
        depth_now = abs(snap["dd_now"])
        elapsed = snap["elapsed"]
        done = episodes[episodes["recovered"]]
        results[key] = {
            "prices": prices,
            "snap": snap,
            "depth_now": depth_now,
            "sub": done[done["depth"] <= -depth_now],
            "cases": fast_similar_cases(episodes, prices, depth_now, elapsed),
            "cur_path": current_drawdown_path(prices, snap),
        }

    # 顶部结论卡片
    cards_html = ""
    for cfg in INDEXES:
        r = results[cfg["key"]]
        cards_html += build_index_card(cfg["label"], r["snap"], r["sub"], r["cases"],
                                       r["snap"]["elapsed"])

    # 各指数的「快速同深度」案例
    sections_html = ""
    for cfg in INDEXES:
        key = cfg["key"]
        r = results[key]
        snap, cases = r["snap"], r["cases"]
        elapsed, depth_now = snap["elapsed"], r["depth_now"]
        if len(cases) == 0:
            continue
        img = plot_fast_cases(
            r["prices"], cases, r["cur_path"], elapsed,
            f"{key}：历史上「快速同深度」的案例（最终跌幅 ≥ {depth_now * 100:.1f}%，"
            f"首次触及用时 ≤ {elapsed} 天）")
        bottomed = int((cases["to_trough"] <= elapsed).sum())
        recovered = int((cases["to_recover"] <= elapsed).sum())
        chips = (f'<span class="chip">第 {elapsed} 天前已见底：{bottomed}/{len(cases)}</span>'
                 f'<span class="chip">已收复前高：{recovered}/{len(cases)}</span>'
                 f'<span class="chip">见底用时中位 {cases["to_trough"].median():.0f} 天</span>'
                 f'<span class="chip">收复用时中位 {cases["to_recover"].median():.0f} 天</span>')
        sections_html += f"""
  <section>
    <h2>{cfg['label']} · 历史上「快速同深度」的案例（{len(cases)} 次）</h2>
    <p class="legend">条件：最终跌幅 ≥ 本轮的 {depth_now * 100:.1f}%，且从见顶算起「首次触及这个跌幅」用时
      ≤ 本轮的 {elapsed} 个交易日。每条曲线从各自峰值起算（纵轴为距峰值回撤），黑线是本轮路径，
      竖虚线是本轮的 {elapsed} 天时点。</p>
    <img src="data:image/png;base64,{img}" alt="{key} 快速同深度案例">
    <div class="chips">{chips}</div>
    {build_cases_table(cases, elapsed)}
  </section>"""

    # 顶部结论文字
    ndx, spx = results["NDX"], results["SPX"]
    bits = []
    for key in ("NDX", "SPX"):
        r = results[key]
        t_med = r["sub"]["to_trough"].median()
        r_med = r["sub"]["to_recover"].median()
        bits.append(f"^{key} 距见底约 <b>{trading_days_text(t_med - r['snap']['elapsed'])}</b>、"
                    f"距收复前高约 <b>{trading_days_text(r_med - r['snap']['elapsed'])}</b>")
    verdict = ("按历史同深度调整的中位经验：" + "；".join(bits) + "。"
               f"但历史上「快速跌到同样幅度」的案例只有 {len(ndx['cases'])} 个（^NDX）/ "
               f"{len(spx['cases'])} 个（^SPX），且两极分化"
               "——1987/1990/2020 型几周内见底，2000/2008/2022 型拖 1~2 年，只能当条件参考，不是时点预测。")

    n_elapsed = ndx["snap"]["elapsed"]
    notes_html = f"""
  <div class="notes">
    <b>口径与局限</b><br>
    ① 回撤事件 = 收盘价跌破此前历史最高收盘（ATH）到重新收复该 ATH 的一段水下期；只统计已收复的完整事件，本轮单独作为当前状态。<br>
    ② 「快速同深度」= 最终跌幅 ≥ 本轮当前回撤，且从见顶算起首次触及该跌幅的用时 ≤ 本轮已走过的交易日数（{n_elapsed} 天）。<br>
    ③ 样本很少（^NDX {len(ndx['cases'])} 次、^SPX {len(spx['cases'])} 次），个别案例即可改变中位数。<br>
    ④ 历史统计只描述条件分布，不构成预测或投资建议。数据来源：Yahoo 原历史 + Sina 日线续尾（^NDX / ^SPX 截至 {ndx['snap']['last_date'].date()}）。
  </div>"""

    html = build_html(ndx["snap"]["last_date"].date(), generated_at, verdict,
                      cards_html, sections_html, notes_html)
    path = os.path.join(OUTPUT_DIR, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)

    # 控制台摘要
    for key in ("NDX", "SPX"):
        r = results[key]
        snap, cases = r["snap"], r["cases"]
        print(f"\n=== {key} === 当前 {snap['dd_now'] * 100:+.2f}%，已 {snap['elapsed']} 个交易日，"
              f"本轮最深 {snap['max_dd'] * 100:.2f}%")
        print(f"  同深度历史 {len(r['sub'])} 次：见底中位 {r['sub']['to_trough'].median():.0f} 天、"
              f"收复中位 {r['sub']['to_recover'].median():.0f} 天")
        print(f"  快速同深度案例 {len(cases)} 次：")
        print(cases[["peak_date", "hit_day", "final_depth", "to_trough", "to_recover"]].to_string(index=False))
    print("\n报告已生成:", path)


if __name__ == "__main__":
    main()




