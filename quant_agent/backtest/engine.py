"""
回测引擎 — 历史数据回测 + 绩效指标计算
支持动态执行 AI 生成的策略代码
"""

import pandas as pd
import numpy as np
import logging
from typing import Optional
from dataclasses import dataclass, field

from config.settings import config as cfg

log = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """回测结果"""
    # 收益指标
    total_return_pct: float = 0.0
    annual_return_pct: float = 0.0
    excess_return_pct: float = 0.0           # 超额收益（vs buy&hold）
    # 风险指标
    annual_volatility_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    max_drawdown_days: int = 0
    # 风险调整收益
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    # 交易指标
    total_trades: int = 0
    win_rate_pct: float = 0.0
    avg_win_pct: float = 0.0
    avg_loss_pct: float = 0.0
    profit_factor: float = 0.0
    # 时序数据
    equity_curve: Optional[pd.Series] = None
    drawdown_curve: Optional[pd.Series] = None
    trade_log: Optional[pd.DataFrame] = None
    # 基准对比
    benchmark_return_pct: float = 0.0
    # 元数据
    strategy_name: str = ""
    symbol: str = ""


class BacktestEngine:
    """
    回测引擎 — 执行策略代码，计算绩效指标。
    A股特性：T+1、涨跌停、佣金印花税
    """

    def __init__(self):
        self.commission = cfg.data.commission
        self.stamp_tax = cfg.data.stamp_tax
        self.slippage = cfg.data.slippage
        self.initial_capital = cfg.backtest.initial_capital
        self.position_size_pct = cfg.backtest.position_size_pct

    # ── 核心回测 ──────────────────────────────────────────────

    def run(
        self,
        df: pd.DataFrame,
        strategy_code: str,
        params: dict,
        strategy_name: str = "",
        benchmark_df: Optional[pd.DataFrame] = None,
    ) -> BacktestResult:
        """
        运行回测。

        df: 行情数据 (date, open, high, low, close, volume)
        strategy_code: generate_signals 函数的 Python 源代码
        params: 策略参数字典
        benchmark_df: 基准指数数据（可选，用于计算超额收益）

        返回 BacktestResult
        """
        log.info(f"回测开始: {strategy_name}")
        df = df.copy().reset_index(drop=True)

        # 1. 动态执行策略代码，获取信号
        signals_df = self._execute_strategy(df, strategy_code, params)

        # 2. 模拟交易
        equity, trade_log = self._simulate_trades(df, signals_df)

        # 3. 计算指标
        result = self._compute_metrics(
            df, equity, trade_log, strategy_name,
            df.get("symbol", [""])[0] if "symbol" in df.columns else "",
        )

        # 4. 基准对比
        if benchmark_df is not None and len(benchmark_df) == len(df):
            result.benchmark_return_pct = (
                benchmark_df["close"].iloc[-1] / benchmark_df["close"].iloc[0] - 1
            ) * 100
            result.excess_return_pct = result.total_return_pct - result.benchmark_return_pct

        log.info(f"回测完成: 总收益 {result.total_return_pct:.2f}%, 夏普 {result.sharpe_ratio:.2f}")
        return result

    def _execute_strategy(
        self, df: pd.DataFrame, code: str, params: dict
    ) -> pd.DataFrame:
        """动态执行策略代码，获取交易信号"""
        # 准备执行环境
        namespace = {"pd": pd, "np": np}

        try:
            exec(code, namespace)
        except Exception as e:
            raise RuntimeError(f"策略代码编译失败: {e}")

        func = namespace.get("generate_signals")
        if func is None:
            raise RuntimeError("策略代码中未找到 generate_signals 函数")

        try:
            signals = func(df.copy(), params)
        except Exception as e:
            raise RuntimeError(f"策略执行失败: {e}")

        if not isinstance(signals, pd.DataFrame):
            raise RuntimeError(f"generate_signals 必须返回 DataFrame，实际返回 {type(signals)}")

        for col in ["signal", "position_pct"]:
            if col not in signals.columns:
                raise RuntimeError(f"返回的 DataFrame 缺少必要列: {col}")

        return signals

    def _simulate_trades(
        self, df: pd.DataFrame, signals: pd.DataFrame
    ) -> tuple:
        """
        模拟交易，逐日计算权益曲线。

        返回: (equity_series, trade_df)
        """
        n = len(df)
        cash = self.initial_capital
        shares = 0.0
        equity = np.zeros(n)
        trades = []
        prev_signal = 0

        for i in range(n):
            close = df["close"].iloc[i]
            signal = signals["signal"].iloc[i] if i < len(signals) else 0
            position_pct = signals["position_pct"].iloc[i] if i < len(signals) else 0

            # 涨跌停限制
            if i > 0:
                prev_close = df["close"].iloc[i - 1]
                limit_up = prev_close * 1.10
                limit_down = prev_close * 0.90

                if signal == 1 and close >= limit_up * 0.995:
                    signal = 0  # 涨停买不到
                if signal == -1 and close <= limit_down * 1.005:
                    signal = 0  # 跌停卖不掉

            # 执行交易
            if signal == 1 and signal != prev_signal and cash > 0:
                # 买入
                target_amount = cash * min(position_pct, self.position_size_pct)
                buy_price = close * (1 + self.slippage)
                buy_shares = int(target_amount / buy_price / 100) * 100  # 整手
                if buy_shares > 0:
                    cost = buy_shares * buy_price
                    commission_fee = max(cost * self.commission, cfg.data.min_commission)
                    total_cost = cost + commission_fee
                    if total_cost <= cash:
                        cash -= total_cost
                        shares += buy_shares
                        trades.append({
                            "date": df["date"].iloc[i] if "date" in df.columns else i,
                            "action": "buy",
                            "price": buy_price,
                            "shares": buy_shares,
                            "cost": total_cost,
                        })

            elif signal == -1 and signal != prev_signal and shares > 0:
                # 卖出 (T+1 由策略信号保证)
                sell_price = close * (1 - self.slippage)
                revenue = shares * sell_price
                commission_fee = max(revenue * self.commission, cfg.data.min_commission)
                tax = revenue * self.stamp_tax
                cash += revenue - commission_fee - tax
                trades.append({
                    "date": df["date"].iloc[i] if "date" in df.columns else i,
                    "action": "sell",
                    "price": sell_price,
                    "shares": shares,
                    "revenue": revenue - commission_fee - tax,
                })
                shares = 0

            prev_signal = signal
            equity[i] = cash + shares * close

        return pd.Series(equity, index=df.index), pd.DataFrame(trades)

    # ── 指标计算 ──────────────────────────────────────────────

    def _compute_metrics(
        self, df: pd.DataFrame, equity: pd.Series,
        trade_log: pd.DataFrame, strategy_name: str, symbol: str
    ) -> BacktestResult:
        """计算全面绩效指标"""

        result = BacktestResult(strategy_name=strategy_name, symbol=symbol)

        n = len(equity)
        if n < 2:
            return result

        # 收益率
        result.total_return_pct = (equity.iloc[-1] / self.initial_capital - 1) * 100
        trading_days = n
        years = trading_days / 252
        if years > 0:
            result.annual_return_pct = (
                (equity.iloc[-1] / self.initial_capital) ** (1 / years) - 1
            ) * 100

        # 日收益率序列
        daily_returns = equity.pct_change().dropna()

        # 波动率
        result.annual_volatility_pct = daily_returns.std() * np.sqrt(252) * 100

        # 最大回撤
        peak = equity.expanding().max()
        drawdown = (equity - peak) / peak
        result.max_drawdown_pct = abs(drawdown.min()) * 100

        # 回撤持续天数
        dd_underwater = drawdown < 0
        if dd_underwater.any():
            dd_groups = (dd_underwater != dd_underwater.shift()).cumsum()
            result.max_drawdown_days = dd_underwater.groupby(dd_groups).sum().max()

        # 夏普比率 (假设无风险利率 2%)
        rf_daily = 0.02 / 252
        excess = daily_returns - rf_daily
        if daily_returns.std() > 0:
            result.sharpe_ratio = excess.mean() / daily_returns.std() * np.sqrt(252)

        # 索提诺比率
        downside = daily_returns[daily_returns < 0]
        if len(downside) > 0 and downside.std() > 0:
            result.sortino_ratio = excess.mean() / downside.std() * np.sqrt(252)

        # 卡尔玛比率
        if result.max_drawdown_pct > 0:
            result.calmar_ratio = result.annual_return_pct / result.max_drawdown_pct

        # 交易统计
        if len(trade_log) > 0 and "action" in trade_log.columns:
            sells = trade_log[trade_log["action"] == "sell"]
            buys = trade_log[trade_log["action"] == "buy"]

            if len(sells) > 0 and len(buys) > 0:
                result.total_trades = len(sells)
                buy_costs = buys["cost"].values
                sell_revenues = sells["revenue"].values

                # 配对盈亏
                wins = 0
                total_profit = 0.0
                total_loss = 0.0
                for j in range(min(len(buy_costs), len(sell_revenues))):
                    pnl = sell_revenues[j] - buy_costs[j]
                    if pnl > 0:
                        wins += 1
                        total_profit += pnl
                    else:
                        total_loss += abs(pnl)

                result.win_rate_pct = (wins / len(sells) * 100) if len(sells) > 0 else 0
                result.avg_win_pct = (total_profit / wins * 100 / self.initial_capital) if wins > 0 else 0
                result.avg_loss_pct = (total_loss / (len(sells) - wins) * 100 / self.initial_capital) if (len(sells) - wins) > 0 else 0
                result.profit_factor = total_profit / total_loss if total_loss > 0 else float("inf")

        result.equity_curve = equity
        result.drawdown_curve = drawdown
        result.trade_log = trade_log

        return result


# ── 便捷函数 ──────────────────────────────────────────────────

def compute_metrics_summary(result: BacktestResult) -> dict:
    """将 BacktestResult 转为字典，便于 Agent 读取"""
    return {
        "total_return_pct": round(result.total_return_pct, 2),
        "annual_return_pct": round(result.annual_return_pct, 2),
        "excess_return_pct": round(result.excess_return_pct, 2),
        "benchmark_return_pct": round(result.benchmark_return_pct, 2),
        "annual_volatility_pct": round(result.annual_volatility_pct, 2),
        "max_drawdown_pct": round(result.max_drawdown_pct, 2),
        "max_drawdown_days": result.max_drawdown_days,
        "sharpe_ratio": round(result.sharpe_ratio, 2),
        "sortino_ratio": round(result.sortino_ratio, 2),
        "calmar_ratio": round(result.calmar_ratio, 2),
        "total_trades": result.total_trades,
        "win_rate_pct": round(result.win_rate_pct, 2),
        "avg_win_pct": round(result.avg_win_pct, 4),
        "avg_loss_pct": round(result.avg_loss_pct, 4),
        "profit_factor": round(result.profit_factor, 2),
    }
