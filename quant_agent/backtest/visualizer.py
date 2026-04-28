"""
可视化模块 — 回测结果图表输出
"""

import os
import logging
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter

from backtest.engine import BacktestResult

log = logging.getLogger(__name__)

# ── 中文字体 ──────────────────────────────────────────────────
plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_backtest(
    result: BacktestResult,
    df: pd.DataFrame,
    output_path: str,
    benchmark_df: pd.DataFrame = None,
):
    """
    生成回测结果可视化图表。

    result: BacktestResult
    df: 原始行情数据
    output_path: 输出图片路径
    benchmark_df: 基准数据（可选）
    """
    fig, axes = plt.subplots(4, 1, figsize=(16, 14))
    # axes index: 0, 1, 2, 3
    fig.suptitle(
        f"Backtest: {result.strategy_name} ({result.symbol})",
        fontsize=16, fontweight="bold",
    )

    dates = df["date"].values if "date" in df.columns else np.arange(len(df))

    # ── Panel 1: 权益曲线 vs 基准 ─────────────────────────────
    ax1 = axes[0]
    equity = result.equity_curve.values if result.equity_curve is not None else []
    if len(equity) > 0:
        min_len = min(len(dates), len(equity))
        ax1.plot(dates[:min_len], equity[:min_len], color="#1f77b4", linewidth=1.8, label="Strategy Equity")
        # 基准
        if benchmark_df is not None and len(benchmark_df) > 0:
            bench_len = min(len(dates), len(benchmark_df))
            bench_equity = result.equity_curve.values[0] * (
                benchmark_df["close"].values[:bench_len] / benchmark_df["close"].values[0]
            )
            ax1.plot(dates[:bench_len], bench_equity, color="gray", linewidth=1, alpha=0.7, label="Benchmark")
        ax1.axhline(y=result.equity_curve.values[0] if len(equity) > 0 else 0, color="black", linestyle="--", alpha=0.5)
        ax1.legend(loc="upper left")
        ax1.set_ylabel("Equity (¥)")
        ax1.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"¥{x:,.0f}"))
    ax1.set_title("Equity Curve", fontsize=13)
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: 回撤 ─────────────────────────────────────────
    ax2 = axes[1]
    if result.drawdown_curve is not None:
        dd = result.drawdown_curve.values
        min_len = min(len(dates), len(dd))
        ax2.fill_between(dates[:min_len], dd[:min_len] * 100, 0, color="red", alpha=0.3)
        ax2.plot(dates[:min_len], dd[:min_len] * 100, color="red", linewidth=1)
        ax2.set_ylabel("Drawdown (%)")
        ax2.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax2.set_title("Drawdown", fontsize=13)
    ax2.grid(True, alpha=0.3)

    # ── Panel 3: 价格 + 买卖信号 ──────────────────────────────
    ax3 = axes[2]
    if len(dates) > 0:
        ax3.plot(dates, df["close"].values[:len(dates)], color="#333333", linewidth=1, alpha=0.8, label="Close")

    # 标记交易
    if result.trade_log is not None and len(result.trade_log) > 0:
        buys = result.trade_log[result.trade_log["action"] == "buy"]
        sells = result.trade_log[result.trade_log["action"] == "sell"]

        # 映射日期到价格
        date_to_price = {}
        if "date" in df.columns:
            for _, row in df.iterrows():
                date_to_price[row["date"]] = row["close"]

        for _, t in buys.iterrows():
            if t["date"] in date_to_price:
                ax3.scatter(t["date"], t.get("price", date_to_price[t["date"]]),
                           color="green", marker="^", s=50, zorder=5, alpha=0.8)
        for _, t in sells.iterrows():
            if t["date"] in date_to_price:
                ax3.scatter(t["date"], t.get("price", date_to_price[t["date"]]),
                           color="red", marker="v", s=50, zorder=5, alpha=0.8)

    ax3.set_title("Price & Trade Signals (▲ Buy  ▼ Sell)", fontsize=13)
    ax3.set_ylabel("Price (¥)")
    ax3.grid(True, alpha=0.3)

    # ── Panel 4: 指标仪表盘 ───────────────────────────────────
    ax4 = axes[3]
    ax4.axis("off")

    from backtest.engine import compute_metrics_summary
    m = compute_metrics_summary(result)

    # 信号灯
    sharpe_color = "green" if m["sharpe_ratio"] >= 1 else ("orange" if m["sharpe_ratio"] >= 0.5 else "red")
    dd_color = "green" if m["max_drawdown_pct"] < 15 else ("orange" if m["max_drawdown_pct"] < 25 else "red")

    text = f"""
    ┌───────────────────── Performance Dashboard ─────────────────────┐
    │                                                                    │
    │  Total Return:     {m['total_return_pct']:>8.2f}%      Annual Return:   {m['annual_return_pct']:>8.2f}%
    │  Benchmark:         {m['benchmark_return_pct']:>8.2f}%      Excess Return:   {m['excess_return_pct']:>8.2f}%
    │                                                                    │
    │  Sharpe Ratio:      {m['sharpe_ratio']:>8.2f}        Sortino Ratio:   {m['sortino_ratio']:>8.2f}
    │  Max Drawdown:      {m['max_drawdown_pct']:>8.2f}%       Calmar Ratio:    {m['calmar_ratio']:>8.2f}
    │                                                                    │
    │  Win Rate:          {m['win_rate_pct']:>8.2f}%       Total Trades:    {m['total_trades']:>8d}
    │  Profit Factor:     {m['profit_factor']:>8.2f}        Volatility:      {m['annual_volatility_pct']:>8.2f}%
    │                                                                    │
    └────────────────────────────────────────────────────────────────────┘
    """
    ax4.text(0.5, 0.5, text, transform=ax4.transAxes, fontsize=9,
             verticalalignment="center", horizontalalignment="center",
             fontfamily="monospace", bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"图表已保存: {output_path}")
