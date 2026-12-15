# reports

各分析脚本的生成物（HTML 报告 / 图表 / CSV），按分析主题分目录，脚本每次运行会覆盖同名文件（文件名不带日期）。

| 目录 | 生成脚本 | 内容 |
|---|---|---|
| `qqq_vs_brk/` | `scripts/Comparison_Script/compare_qqq_with_brk.py` | `10y.png`（净值/回撤/逐年收益三连图）、`yearly_returns.csv` |
| `qqq_spy_brk/` | `scripts/Comparison_Script/compare_qqq_spy_brk_report.py` | `report.html`（过去 30 年 & 20 年长期表现报告） |
| `etf_window_returns/` | `scripts/LETF/calc_window_returns.py` | `report.html`（QQQ/SPY 及各杠杆 ETF 各时间窗口涨跌幅） |
| `spx_analog_periods/` | `scripts/find_spx_analog_periods.py` | `analog_periods.csv`、`forward_return_summary.csv`、3 张 PNG |
| `correction_duration/` | `scripts/Analysis_Script/analyze_current_correction.py` | `report.html`（^NDX / ^SPX 本轮调整还要多久——历史回撤事件条件统计）、`episodes.csv`、`depth_bucket_stats.csv`、`first_touch_cases.csv`、`day_n_cases.csv`、`analog_windows.csv`、4 张 PNG |

约定：
- 原始数据放 `data/`，图片素材（README 引用）放 `screenshot/`，分析说明文档放 `docs/`。
- 本目录只放"可由脚本重新生成"的产物，命名保持稳定，方便直接覆盖和对比。
