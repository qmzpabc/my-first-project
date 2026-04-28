"""
因子解析 Agent — 数据清洗 → 因子计算 → 有效性筛选
输入：股票代码、时间范围
输出：有效量化因子列表（动量、波动率、成交量、估值等）
"""

import pandas as pd
import numpy as np
import logging
from typing import Optional

from agents.base_agent import BaseAgent
from config.settings import config as cfg

log = logging.getLogger(__name__)

FACTOR_SYSTEM_PROMPT = """You are a quantitative factor analyst agent specialized in Chinese A-share markets.

Your task: given stock market data, identify and rank the most predictive quantitative factors.

## Your Capabilities
1. Analyze price/volume data to identify effective factors
2. Compute standard quant factors: momentum, volatility, volume, valuation, etc.
3. Rank factors by predictive power (IC, information ratio)
4. Filter out redundant/collinear factors

## Factor Categories to Consider
### Price Factors
- Momentum (5d/10d/20d/60d returns)
- Reversal (short-term mean reversion)
- Price position (vs 20/60/120 day high/low)
- Moving average crossovers (MA5/MA10/MA20/MA60)

### Volatility Factors
- Historical volatility (5d/10d/20d)
- ATR (Average True Range)
- Bollinger Band width/position
- Beta (vs benchmark)

### Volume Factors
- Volume ratio (vs 5d/20d average)
- Volume-price trend
- Turnover rate anomaly
- OBV (On-Balance Volume) divergence

### Valuation Factors (if available)
- PE/PB percentile
- Price-to-sales
- Dividend yield anomaly

## Output Format
Return a JSON object with:
{
  "factors": [
    {
      "name": "factor name",
      "category": "momentum|volatility|volume|valuation|other",
      "description": "What this factor measures",
      "direction": "positive|negative|neutral",
      "ic_estimate": 0.0,        // estimated Information Coefficient
      "stability": "high|medium|low",
      "calculation": "pseudo-code for computing this factor"
    }
  ],
  "ranking_rationale": "Brief explanation of why these factors were selected",
  "excluded_factors": ["factor names that were considered but excluded"],
  "market_regime_note": "Current market regime assessment"
}

## Rules
- Rank factors by expected predictive power
- Prefer factors with economic rationale over pure statistical patterns
- Consider the current market regime (choppy/trending/volatile)
- Limit to top 10-15 factors
- Chinese market specifics: T+1 rule makes daily momentum tricky; retail-dominated so sentiment/volume often matter more"""


class FactorAgent(BaseAgent):
    """因子解析 Agent — 负责发现和筛选有效量化因子"""

    name = "FactorAgent"

    def analyze(
        self,
        symbol: str,
        name: str,
        df: pd.DataFrame,
        data_summary: dict,
        extra_context: str = "",
    ) -> dict:
        """
        分析股票数据，输出有效因子列表。

        返回: {"factors": [...], "ranking_rationale": "...", ...}
        """
        self.log_step("开始因子分析", f"symbol={symbol} name={name}")

        # 构建 user prompt
        user_msg = self._build_factor_prompt(symbol, name, df, data_summary, extra_context)
        result = self.chat_json(FACTOR_SYSTEM_PROMPT, user_msg, temperature=0.3)

        # 验证结果
        if "factors" not in result:
            log.warning(f"[{self.name}] 返回结果缺少 'factors' 字段，使用默认值")
            result["factors"] = []

        n = len(result.get("factors", []))
        self.log_step("因子分析完成", f"发现 {n} 个有效因子")
        return result

    def _build_factor_prompt(
        self, symbol: str, name: str, df: pd.DataFrame,
        data_summary: dict, extra_context: str
    ) -> str:
        """构建因子分析 prompt"""

        # 计算一些描述性统计
        stats = self._compute_stats(df)

        prompt = f"""## Task: Factor Analysis for {symbol} ({name})

### Data Summary
- Date Range: {data_summary.get('date_range', 'N/A')}
- Total Trading Days: {data_summary.get('total_rows', 0)}
- Latest Close: ¥{data_summary.get('close_stats', {}).get('latest', 'N/A')}
- Total Period Return: {data_summary.get('return_stats', {}).get('total_return_pct', 0):.2f}%
- Annualized Volatility: {data_summary.get('return_stats', {}).get('annual_volatility_pct', 0):.2f}%
- Max Drawdown: {data_summary.get('return_stats', {}).get('max_drawdown_pct', 0):.2f}%

### Statistical Features
{stats}

### Additional Context
{extra_context if extra_context else 'None'}

Please analyze this data and return the factor JSON per the system prompt instructions.
Focus on factors that are most likely to generate alpha in this specific stock.
"""
        return prompt

    def _compute_stats(self, df: pd.DataFrame) -> str:
        """计算描述性统计供 Agent 参考"""
        if df is None or df.empty:
            return "No data available"

        lines = []
        close = df["close"]

        # 收益统计
        lines.append("Recent Returns:")
        for p in [5, 10, 20, 60]:
            if len(df) > p:
                ret = (close.iloc[-1] / close.iloc[-p] - 1) * 100
                lines.append(f"  {p}d return: {ret:.2f}%")

        # 波动率
        for p in [5, 20, 60]:
            if len(df) > p:
                vol = close.pct_change().rolling(p).std().iloc[-1] * np.sqrt(252) * 100
                lines.append(f"  {p}d volatility (ann): {vol:.2f}%")

        # 成交量趋势
        if "volume" in df.columns and len(df) > 20:
            vol_ratio = df["volume"].iloc[-5:].mean() / df["volume"].iloc[-20:].mean()
            lines.append(f"  Volume ratio (5d vs 20d): {vol_ratio:.2f}")

        # MA 信号
        for p in [5, 10, 20, 60]:
            if len(df) > p:
                ma = close.rolling(p).mean().iloc[-1]
                above = "above" if close.iloc[-1] > ma else "below"
                pct = abs(close.iloc[-1] / ma - 1) * 100
                lines.append(f"  Price vs MA{p}: {above} by {pct:.2f}%")

        return "\n".join(lines)
