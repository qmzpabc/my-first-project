"""
回测执行 Agent — 封装回测引擎，提供 Agent 接口
输入：策略代码、历史数据
输出：回测结果 + 指标摘要
"""

import logging
import pandas as pd
from typing import Optional

from agents.base_agent import BaseAgent
from backtest.engine import BacktestEngine, BacktestResult, compute_metrics_summary

log = logging.getLogger(__name__)


class BacktestAgent(BaseAgent):
    """回测执行 Agent — 负责运行回测并解读结果"""

    name = "BacktestAgent"

    def __init__(self):
        super().__init__()
        self.engine = BacktestEngine()

    def execute(
        self,
        df: pd.DataFrame,
        strategy_code: str,
        params: dict,
        strategy_name: str = "",
        benchmark_df: Optional[pd.DataFrame] = None,
    ) -> BacktestResult:
        """
        执行策略回测。

        返回 BacktestResult 对象，包含所有指标和时序数据。
        """
        self.log_step("开始回测执行", strategy_name)

        try:
            result = self.engine.run(
                df=df,
                strategy_code=strategy_code,
                params=params,
                strategy_name=strategy_name,
                benchmark_df=benchmark_df,
            )
            self._log_result(result)
            return result
        except Exception as e:
            log.error(f"[{self.name}] 回测执行失败: {e}")
            raise

    def interpret(self, result: BacktestResult) -> str:
        """使用 AI 解读回测结果"""
        metrics = compute_metrics_summary(result)

        prompt = f"""## Backtest Results for {result.strategy_name} ({result.symbol})

{self._format_metrics(metrics)}

Please provide a concise interpretation:
1. Overall performance assessment (excellent / good / mediocre / poor)
2. Key strengths (1-2 bullets)
3. Key weaknesses (1-2 bullets)  
4. One actionable improvement suggestion

Keep it under 200 words."""

        system = "You are a quantitative analyst. Provide concise, data-driven interpretation of backtest results."
        return self.chat(system, prompt, temperature=0.3)

    def _log_result(self, result: BacktestResult):
        metrics = compute_metrics_summary(result)
        log.info(
            f"[{self.name}] 回测完成: "
            f"总收益={metrics['total_return_pct']:.2f}% "
            f"夏普={metrics['sharpe_ratio']:.2f} "
            f"最大回撤={metrics['max_drawdown_pct']:.2f}% "
            f"胜率={metrics['win_rate_pct']:.2f}% "
            f"{'✓' if metrics['total_return_pct'] > 0 else '✗'}"
        )

    def _format_metrics(self, metrics: dict) -> str:
        return "\n".join(f"- {k}: {v}" for k, v in metrics.items())
