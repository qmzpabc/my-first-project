"""
策略推理 Agent — 长链推理 → 策略逻辑生成 → Python 代码编写
输入：有效因子列表
输出：完整可运行的量化策略 + Python 代码
"""

import logging
import re
from agents.base_agent import BaseAgent

log = logging.getLogger(__name__)

STRATEGY_SYSTEM_PROMPT = """You are a quantitative strategy engineer specializing in Chinese A-share markets.

Your task: Given a set of quantitative factors, design a complete, executable trading strategy.

## Your Capabilities
1. Chain-of-thought reasoning to derive strategy logic from factors
2. Generate production-ready Python strategy code
3. Ensure the code is self-contained and runnable
4. Handle Chinese market specifics: T+1 rule, 涨跌停 (10% limit up/down), stamp tax (0.1% on sell)

## Strategy Design Principles
1. Start simple — combine 2-4 factors for a robust signal
2. Use weighted/scored approaches rather than hard thresholds when possible
3. Always respect T+1: positions bought today cannot be sold until next trading day
4. Include risk management: stop-loss, take-profit, position sizing
5. Handle edge cases: limit-up can't buy, limit-down can't sell, insufficient data

## Code Requirements
Generate a Python function with this EXACT signature:

```python
def generate_signals(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    \"\"\"
    生成交易信号。
    
    Parameters
    ----------
    df : pd.DataFrame
        包含 columns: date, open, high, low, close, volume
    params : dict
        策略参数，由 AI 自动设定
        
    Returns
    -------
    pd.DataFrame
        新增 column:
        - signal: 1=buy, -1=sell, 0=hold
        - position_pct: 0.0~1.0 建议仓位比例
    \"\"\"
    ...
```

The code must:
- Be self-contained (all calculations inside the function)
- Use only pandas and numpy (no external ML libraries)
- Handle NaN values properly with fillna(0) or ffill
- Include comments explaining the logic
- Return a DataFrame with at minimum 'signal' and 'position_pct' columns

## Output Format
```json
{
  "strategy_name": "Descriptive strategy name in English",
  "strategy_name_cn": "策略中文名",
  "strategy_type": "trend_following|mean_reversion|momentum|multi_factor|arbitrage",
  "rationale": "Step-by-step reasoning: why this combination of factors, how they interact, expected behavior in different market regimes",
  "entry_conditions": "Clear English description of when to buy",
  "exit_conditions": "Clear English description of when to sell",
  "risk_management": "Stop-loss/take-profit/position sizing rules",
  "expected_holding_period": "intraday|1-3 days|3-10 days|10-30 days|30+ days",
  "suitable_market": "trending|ranging|volatile|all",
  "params": {
    "param_name": default_value
  },
  "code": "Full Python code for generate_signals function"
}
```

IMPORTANT: The 'code' field must contain valid, runnable Python. No markdown fencing, no truncated code. The function MUST be named 'generate_signals'.
"""


class StrategyAgent(BaseAgent):
    """策略推理 Agent — 从因子生成可执行策略"""

    name = "StrategyAgent"

    def design_strategy(
        self,
        symbol: str,
        name: str,
        factors: list,
        data_summary: dict,
        ranking_rationale: str = "",
    ) -> dict:
        """
        根据因子列表设计交易策略。

        返回: {strategy_name, code, params, rationale, ...}
        """
        self.log_step("开始策略设计", f"基于 {len(factors)} 个因子")

        # 构建因子摘要
        factor_desc = self._format_factors(factors)

        user_msg = f"""## Task: Design Trading Strategy

### Stock
- Symbol: {symbol}
- Name: {name}

### Market Context
- Date Range: {data_summary.get('date_range', 'N/A')}
- Recent Total Return: {data_summary.get('return_stats', {}).get('total_return_pct', 0):.2f}%
- Annual Volatility: {data_summary.get('return_stats', {}).get('annual_volatility_pct', 0):.2f}%
- Max Drawdown: {data_summary.get('return_stats', {}).get('max_drawdown_pct', 0):.2f}%

### Available Factors (ranked by predictiveness)
{factor_desc}

### Factor Analyst's Rationale
{ranking_rationale if ranking_rationale else 'No additional rationale provided.'}

### Requirements
1. Select the most promising 2-4 factors and combine them into a coherent strategy
2. Design clear entry/exit rules
3. Generate complete Python code for the generate_signals function
4. The strategy must be production-ready and handle all edge cases

Return the complete strategy JSON as specified in the system prompt.
"""
        result = self.chat_json(STRATEGY_SYSTEM_PROMPT, user_msg, temperature=0.3)

        # 验证
        required = ["strategy_name", "code", "params", "rationale"]
        for field in required:
            if field not in result:
                log.warning(f"[{self.name}] 返回缺少字段: {field}")
                if field == "code":
                    raise ValueError(f"策略生成失败：缺少代码字段")
                result[field] = ""

        # 提取纯代码
        code = result.get("code", "")
        clean_code = self._extract_code(code)
        if not clean_code or "def generate_signals" not in clean_code:
            raise ValueError("生成的代码中未找到 generate_signals 函数")
        result["code"] = clean_code

        self.log_step("策略设计完成", result.get("strategy_name", "unknown"))
        return result

    def _format_factors(self, factors: list) -> str:
        """将因子列表格式化为可读字符串"""
        lines = []
        for i, f in enumerate(factors, 1):
            name = f.get("name", f"Factor_{i}")
            cat = f.get("category", "unknown")
            desc = f.get("description", "")
            direction = f.get("direction", "neutral")
            ic = f.get("ic_estimate", "N/A")
            calc = f.get("calculation", "")
            lines.append(f"{i}. **{name}** [{cat}]  dir={direction}  IC≈{ic}")
            lines.append(f"   Description: {desc}")
            lines.append(f"   Calculation: {calc}")
            lines.append("")
        return "\n".join(lines)

    def _extract_code(self, code_text: str) -> str:
        """从 AI 返回的文本中提取纯 Python 代码"""
        # 移除可能的 markdown 代码块
        code_text = code_text.strip()

        # 尝试匹配 ```python ... ```
        pattern = r"```(?:python)?\s*\n(.*?)```"
        match = re.search(pattern, code_text, re.DOTALL)
        if match:
            return match.group(1).strip()

        # 尝试匹配 ``` ... ```
        if code_text.startswith("```"):
            lines = code_text.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            code_text = "\n".join(lines)

        return code_text.strip()
