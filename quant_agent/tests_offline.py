"""
回测引擎 + 可视化 + 报告 离线单元测试（不依赖网络和 DeepSeek API）
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def make_synthetic_data(n: int = 500) -> pd.DataFrame:
    """生成合成日线数据，模拟真实走势"""
    np.random.seed(42)
    dates = pd.date_range(start="2020-01-01", periods=n, freq="B")

    # 模拟价格走势（带趋势 + 波动）
    returns = np.random.normal(0.0005, 0.02, n)
    returns[:n//3] += 0.001   # 上涨段
    returns[n//3:2*n//3] -= 0.0005  # 震荡段
    returns[2*n//3:] += 0.0015  # 再次上涨

    close = 50 * np.exp(np.cumsum(returns))
    high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
    open_p = np.roll(close, 1) * (1 + np.random.normal(0, 0.005, n))
    open_p[0] = close[0]
    volume = np.random.lognormal(15, 0.8, n) * 100

    df = pd.DataFrame({
        "date": dates,
        "open": open_p,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })
    # 修正 high/low 逻辑
    for i in range(n):
        prices = [df["open"].iloc[i], df["close"].iloc[i]]
        df.loc[df.index[i], "high"] = max(prices) * (1 + abs(np.random.normal(0, 0.005)))
        df.loc[df.index[i], "low"] = min(prices) * (1 - abs(np.random.normal(0, 0.005)))

    return df


def test_all():
    print("=" * 60)
    print("Quant Agent — Unit Tests (Offline)")
    print("=" * 60)

    # ── 数据层 ──
    print("\n=== Test 1: Data Layer ===")
    from data.fetcher import clean_data, data_summary, train_test_split

    df = make_synthetic_data(500)
    print(f"  Synthetic data: {len(df)} rows")

    df = clean_data(df)
    assert len(df) == 500, "Clean should preserve rows"
    print("  ✅ clean_data")

    summary = data_summary(df, "TEST")
    assert "date_range" in summary
    assert summary["close_stats"]["latest"] > 0
    print(f"  Latest close: {summary['close_stats']['latest']:.2f}")
    print(f"  Total return: {summary['return_stats']['total_return_pct']:.2f}%")
    print("  ✅ data_summary")

    train, test = train_test_split(df)
    assert len(train) + len(test) == len(df)
    print(f"  Train: {len(train)}, Test: {len(test)}")
    print("  ✅ train_test_split")

    # ── 回测引擎: 双均线策略 ──
    print("\n=== Test 2: Backtest Engine — MA Crossover ===")
    from backtest.engine import BacktestEngine, compute_metrics_summary

    strategy_code = '''
def generate_signals(df, params):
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
        if df["ma_fast"].iloc[i] > df["ma_slow"].iloc[i] and \
           df["ma_fast"].iloc[i-1] <= df["ma_slow"].iloc[i-1]:
            signal[i] = 1
            position_pct[i] = 0.8
        elif df["ma_fast"].iloc[i] < df["ma_slow"].iloc[i] and \
             df["ma_fast"].iloc[i-1] >= df["ma_slow"].iloc[i-1]:
            signal[i] = -1
            position_pct[i] = 0.0

    return pd.DataFrame({"signal": signal, "position_pct": position_pct}, index=df.index)
'''

    engine = BacktestEngine()
    result = engine.run(
        df=df, strategy_code=strategy_code,
        params={"fast": 5, "slow": 20},
        strategy_name="MA Crossover (5, 20)",
    )

    m = compute_metrics_summary(result)
    print(f"  Total Return: {m['total_return_pct']:.2f}%")
    print(f"  Sharpe: {m['sharpe_ratio']:.2f}")
    print(f"  Max DD: {m['max_drawdown_pct']:.2f}%")
    print(f"  Win Rate: {m['win_rate_pct']:.2f}%")
    print(f"  Trades: {m['total_trades']}")
    print(f"  Profit Factor: {m['profit_factor']:.2f}")

    assert result.total_return_pct != 0, "Should have return"
    assert result.sharpe_ratio != 0 or result.max_drawdown_pct != 0
    print("  ✅ Backtest engine works")

    # ── 回测引擎: RSI 策略 ──
    print("\n=== Test 3: Backtest Engine — RSI Mean Reversion ===")

    rsi_code = '''
def generate_signals(df, params):
    period = params.get("period", 14)
    oversold = params.get("oversold", 30)
    overbought = params.get("overbought", 70)

    df = df.copy()
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    signal = [0] * len(df)
    position_pct = [0.0] * len(df)

    for i in range(1, len(df)):
        if pd.isna(rsi.iloc[i]):
            continue
        if rsi.iloc[i] < oversold and rsi.iloc[i-1] >= oversold:
            signal[i] = 1
            position_pct[i] = 0.8
        elif rsi.iloc[i] > overbought and rsi.iloc[i-1] <= overbought:
            signal[i] = -1
            position_pct[i] = 0.0

    return pd.DataFrame({"signal": signal, "position_pct": position_pct}, index=df.index)
'''

    result2 = engine.run(
        df=df, strategy_code=rsi_code,
        params={"period": 14, "oversold": 30, "overbought": 70},
        strategy_name="RSI Mean Reversion",
    )

    m2 = compute_metrics_summary(result2)
    print(f"  Total Return: {m2['total_return_pct']:.2f}%")
    print(f"  Sharpe: {m2['sharpe_ratio']:.2f}")
    print(f"  Win Rate: {m2['win_rate_pct']:.2f}%")
    print(f"  Trades: {m2['total_trades']}")
    print("  ✅ RSI strategy works")

    # ── 基准对比 ──
    print("\n=== Test 4: Benchmark Comparison ===")
    benchmark = make_synthetic_data(500)
    result3 = engine.run(
        df=df, strategy_code=strategy_code,
        params={"fast": 5, "slow": 20},
        strategy_name="MA with Benchmark",
        benchmark_df=benchmark,
    )
    m3 = compute_metrics_summary(result3)
    print(f"  Excess Return vs Benchmark: {m3['excess_return_pct']:.2f}%")
    print("  ✅ Benchmark comparison works")

    # ── 可视化 ──
    print("\n=== Test 5: Visualization ===")
    from backtest.visualizer import plot_backtest
    import tempfile
    chart_path = os.path.join(tempfile.gettempdir(), "test_quant_chart.png")
    plot_backtest(result, df, chart_path)
    size = os.path.getsize(chart_path)
    print(f"  Chart: {chart_path} ({size:,} bytes)")
    assert size > 1000, "Chart should be non-trivial"
    print("  ✅ Visualizer works")

    # ── 报告生成 ──
    print("\n=== Test 6: Report Generation ===")
    from report.generator import generate_markdown_report, generate_json_report
    import tempfile

    pipeline = {
        "meta": {"symbol": "TEST", "name": "测试策略", "timestamp": "2026-01-01", "years": 3},
        "stages": {
            "data": {"status": "ok"},
            "factor": {
                "status": "ok",
                "factors": [
                    {"name": "Momentum_20d", "category": "momentum", "direction": "positive", "ic_estimate": 0.05},
                    {"name": "Volatility_10d", "category": "volatility", "direction": "negative", "ic_estimate": -0.03},
                    {"name": "Volume_Ratio", "category": "volume", "direction": "positive", "ic_estimate": 0.04},
                ],
                "ranking_rationale": "Momentum factors show the strongest predictive power in trending markets."
            },
            "strategy": {
                "status": "ok",
                "strategy_name": "MA Crossover",
                "strategy_type": "trend_following",
                "params": {"fast": 5, "slow": 20},
            },
            "backtest": {
                "status": "ok",
                "metrics": m,
                "interpretation": "The MA crossover strategy captures trending phases well but struggles in ranging markets."
            },
            "risk": {
                "status": "ok",
                "final_verdict": "CONDITIONAL_PASS",
                "overall_score": 72,
                "risk_level": "MEDIUM",
                "strengths": ["Simple and interpretable", "Good in trending markets"],
                "weaknesses": ["Low Sharpe ratio", "Few trades in consolidation"],
                "recommendations": ["Add volume filter", "Add stop-loss", "Consider adaptive parameters"],
            },
        },
    }

    md_path = generate_markdown_report(pipeline)
    md_size = os.path.getsize(md_path)
    print(f"  MD report: {md_path} ({md_size:,} bytes)")
    assert md_size > 500
    print("  ✅ Markdown report generated")

    json_path = os.path.join(tempfile.gettempdir(), "test_report.json")
    generate_json_report(pipeline, json_path)
    json_size = os.path.getsize(json_path)
    print(f"  JSON report: {json_path} ({json_size:,} bytes)")
    assert json_size > 500
    print("  ✅ JSON report generated")

    # ── Agent 基类 (不调用 API) ──
    print("\n=== Test 7: Agent Base Class ===")
    from agents.base_agent import BaseAgent
    agent = BaseAgent(name="TestAgent")
    assert agent.name == "TestAgent"
    agent.add_context("user", "test message")
    assert len(agent.get_context()) == 1
    agent.clear_context()
    assert len(agent.get_context()) == 0
    print("  ✅ BaseAgent OK")

    # ── 配置验证 ──
    print("\n=== Test 8: Configuration ===")
    from config.settings import Config
    c = Config()
    assert c.backtest.initial_capital == 1_000_000
    assert c.data.commission == 0.0003
    assert c.agent.max_retries == 3
    print(f"  Model: {c.deepseek.model}")
    print(f"  Base URL: {c.deepseek.base_url}")
    print("  ✅ Configuration valid")

    # ── 策略代码提取 ──
    print("\n=== Test 9: Code Extraction ===")
    from agents.strategy_agent import StrategyAgent
    sa = StrategyAgent()

    # 测试 markdown 包裹
    code_with_md = "```python\ndef generate_signals(df, params):\n    return df\n```"
    extracted = sa._extract_code(code_with_md)
    assert "def generate_signals" in extracted
    assert "```" not in extracted
    print("  ✅ Code extraction (markdown)")

    # 测试 plain code
    plain = "def generate_signals(df, params):\n    return df"
    extracted2 = sa._extract_code(plain)
    assert "def generate_signals" in extracted2
    print("  ✅ Code extraction (plain)")

    # ── 因子格式化 ──
    print("\n=== Test 10: Factor Formatting ===")
    factors = [
        {"name": "Momentum", "category": "momentum", "direction": "positive", "ic_estimate": 0.05, "description": "Price momentum", "calculation": "close.pct_change(20)"},
        {"name": "Volatility", "category": "volatility", "direction": "negative", "ic_estimate": -0.03, "description": "Historical vol", "calculation": "std(returns, 20)"},
    ]
    formatted = sa._format_factors(factors)
    assert "Momentum" in formatted
    assert "momentum" in formatted
    print("  ✅ Factor formatting")

    print("\n" + "=" * 60)
    print("✅ ALL 10 TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    test_all()
