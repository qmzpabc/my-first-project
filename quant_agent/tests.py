"""
回测引擎 + 数据层单元测试（不需要 DeepSeek API）
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from data.fetcher import clean_data, data_summary, train_test_split
from backtest.engine import BacktestEngine, BacktestResult, compute_metrics_summary


def test_data_pipeline():
    """测试数据获取+清洗"""
    print("=== Test 1: Data Pipeline ===")
    from data.fetcher import fetch_daily_kline
    df = fetch_daily_kline("600519", years=2)
    print(f"  Raw rows: {len(df)}")

    df = clean_data(df)
    print(f"  Clean rows: {len(df)}")

    summary = data_summary(df, "600519")
    print(f"  Latest close: {summary['close_stats']['latest']}")
    print(f"  Total return: {summary['return_stats']['total_return_pct']:.2f}%")
    print(f"  Volatility: {summary['return_stats']['annual_volatility_pct']:.2f}%")

    train, test = train_test_split(df)
    print(f"  Train: {len(train)}  Test: {len(test)}")
    print("  ✅ Data pipeline OK\n")
    return df


def test_backtest_moving_average(df):
    """测试均线策略回测"""
    print("=== Test 2: MA Crossover Backtest ===")

    strategy_code = '''
def generate_signals(df, params):
    """双均线交叉策略"""
    fast = params.get("fast", 5)
    slow = params.get("slow", 20)

    df = df.copy()
    df["ma_fast"] = df["close"].rolling(fast).mean()
    df["ma_slow"] = df["close"].rolling(slow).mean()

    signal = [0] * len(df)
    position_pct = [0.0] * len(df)

    for i in range(1, len(df)):
        if pd.isna(df["ma_fast"].iloc[i]) or pd.isna(df["ma_slow"].iloc[i]):
            continue

        # Golden cross: buy
        if df["ma_fast"].iloc[i] > df["ma_slow"].iloc[i] and \
           df["ma_fast"].iloc[i-1] <= df["ma_slow"].iloc[i-1]:
            signal[i] = 1
            position_pct[i] = 0.8

        # Death cross: sell
        elif df["ma_fast"].iloc[i] < df["ma_slow"].iloc[i] and \
             df["ma_fast"].iloc[i-1] >= df["ma_slow"].iloc[i-1]:
            signal[i] = -1
            position_pct[i] = 0.0

    return pd.DataFrame({"signal": signal, "position_pct": position_pct}, index=df.index)
'''

    engine = BacktestEngine()
    result = engine.run(
        df=df,
        strategy_code=strategy_code,
        params={"fast": 5, "slow": 20},
        strategy_name="MA Crossover",
    )

    m = compute_metrics_summary(result)
    print(f"  Total Return: {m['total_return_pct']:.2f}%")
    print(f"  Sharpe: {m['sharpe_ratio']:.2f}")
    print(f"  Max DD: {m['max_drawdown_pct']:.2f}%")
    print(f"  Win Rate: {m['win_rate_pct']:.2f}%")
    print(f"  Trades: {m['total_trades']}")
    print("  ✅ Backtest engine OK\n")
    return result


def test_visualizer(df, result):
    """测试可视化"""
    print("=== Test 3: Visualization ===")
    from backtest.visualizer import plot_backtest
    import tempfile
    path = os.path.join(tempfile.gettempdir(), "test_quant_chart.png")
    plot_backtest(result, df, path)
    file_size = os.path.getsize(path)
    print(f"  Chart saved: {path} ({file_size} bytes)")
    print("  ✅ Visualizer OK\n")


def test_report(result):
    """测试报告生成"""
    print("=== Test 4: Report Generation ===")
    from report.generator import generate_markdown_report, generate_json_report
    import tempfile

    pipeline_result = {
        "meta": {"symbol": "600519", "name": "贵州茅台", "timestamp": "2026-01-01", "years": 2},
        "stages": {
            "data": {"status": "ok"},
            "factor": {
                "status": "ok",
                "factors": [
                    {"name": "Momentum_20d", "category": "momentum", "direction": "positive", "ic_estimate": 0.05},
                    {"name": "Volatility_10d", "category": "volatility", "direction": "negative", "ic_estimate": -0.03},
                ],
                "ranking_rationale": "Momentum and volatility are the most predictive factors"
            },
            "strategy": {
                "status": "ok",
                "strategy_name": "MA Crossover",
                "strategy_type": "trend_following",
                "params": {"fast": 5, "slow": 20},
            },
            "backtest": {
                "status": "ok",
                "metrics": compute_metrics_summary(result),
                "interpretation": "The MA crossover strategy shows moderate performance."
            },
            "risk": {
                "status": "ok",
                "final_verdict": "CONDITIONAL_PASS",
                "overall_score": 72,
                "risk_level": "MEDIUM",
                "strengths": ["Simple and interpretable", "Good win rate"],
                "weaknesses": ["Low Sharpe ratio", "Few trades"],
                "recommendations": ["Add volume filter", "Add stop-loss"],
            },
        },
    }

    md_path = generate_markdown_report(pipeline_result)
    print(f"  MD report: {md_path}")
    print(f"  Size: {os.path.getsize(md_path)} bytes")

    json_path = os.path.join(tempfile.gettempdir(), "test_report.json")
    generate_json_report(pipeline_result, json_path)
    print(f"  JSON report: {json_path}")
    print("  ✅ Report generation OK\n")


if __name__ == "__main__":
    print("=" * 60)
    print("Quant Agent — Unit Tests (Backtest Engine + Data)")
    print("=" * 60)
    print()

    df = test_data_pipeline()
    result = test_backtest_moving_average(df)
    test_visualizer(df, result)
    test_report(result)

    print("=" * 60)
    print("✅ ALL TESTS PASSED")
    print("=" * 60)
