"""
风控校验 Agent — 风险评估 + 压力测试 + 合规校验
输入：回测结果
输出：风险评估报告 + 通过/不通过结论
"""

import logging
from agents.base_agent import BaseAgent
from backtest.engine import BacktestResult, compute_metrics_summary
from config.settings import config as cfg

log = logging.getLogger(__name__)

RISK_SYSTEM_PROMPT = """You are a risk control officer for quantitative trading strategies in Chinese A-share markets.

Your task: Review backtest results and perform comprehensive risk assessment.

## Your Responsibilities
1. Analyze all performance and risk metrics
2. Identify hidden risks (overfitting, look-ahead bias, survivorship bias)
3. Evaluate compliance with regulatory requirements
4. Perform stress-test reasoning (how would strategy perform in extreme scenarios?)
5. Issue a PASS / CONDITIONAL PASS / FAIL verdict

## Risk Checklist
### Quantitative Checks
- Sharpe ratio >= 1.0 preferred (>= 0.5 minimum)
- Max drawdown <= 25%
- Win rate >= 40%
- Profit factor >= 1.2
- Calmar ratio >= 0.5
- Total trades >= 20 for statistical significance

### Qualitative Checks
- Strategy logic has economic rationale (not pure data mining)
- Risk management rules exist (stop-loss, position limits)
- No look-ahead bias in signal calculation
- Handles edge cases (limit up/down, suspension, delisting)
- Position sizing is reasonable

### Chinese Market Specific
- Respects T+1 settlement rule
- Compliant with short-selling restrictions
- No illegal market manipulation patterns
- Tax/fee structure considered

## Output Format
```json
{
  "verdict": "PASS|CONDITIONAL_PASS|FAIL",
  "overall_score": 0-100,
  "risk_level": "LOW|MEDIUM|HIGH|CRITICAL",
  "strengths": ["list of strategy strengths"],
  "weaknesses": ["list of strategy weaknesses"],
  "risk_factors": [
    {
      "factor": "risk name",
      "severity": "LOW|MEDIUM|HIGH|CRITICAL",
      "description": "detailed explanation"
    }
  ],
  "stress_scenarios": [
    {
      "scenario": "scenario name (e.g. 2015 crash, COVID crash)",
      "expected_impact": "how strategy would behave",
      "survival_likelihood": "HIGH|MEDIUM|LOW"
    }
  ],
  "recommendations": ["actionable improvement suggestions"],
  "compliance_notes": "any regulatory concerns"
}
```
"""


class RiskAgent(BaseAgent):
    """风控校验 Agent — 全面风险评估与合规审查"""

    name = "RiskAgent"

    def evaluate(
        self,
        result: BacktestResult,
        strategy_info: dict,
        factors: list,
    ) -> dict:
        """
        评估回测结果，输出风险报告。

        strategy_info: 策略元信息 {strategy_name, strategy_type, rationale, ...}
        factors: 使用的因子列表

        返回: {verdict, score, risk_level, strengths, weaknesses, ...}
        """
        self.log_step("开始风控评估")

        # 计算指标摘要
        metrics = compute_metrics_summary(result)

        # 自动评分的硬指标
        hard_checks = self._hard_checks(metrics, strategy_info)

        # 构建 prompt
        user_msg = self._build_risk_prompt(result, metrics, strategy_info, factors, hard_checks)

        risk_report = self.chat_json(RISK_SYSTEM_PROMPT, user_msg, temperature=0.2)

        # 综合 AI + 硬指标
        final_verdict = self._merge_verdict(risk_report, hard_checks)

        self.log_step("风控评估完成", f"结论: {final_verdict['final_verdict']} (综合分: {final_verdict['overall_score']})")
        return final_verdict

    def _hard_checks(self, metrics: dict, strategy_info: dict) -> dict:
        """硬性指标自动检查"""
        failures = []
        warnings = []

        checks = [
            ("sharpe_ratio", metrics.get("sharpe_ratio", 0), 0.5, 1.0, "夏普比率"),
            ("max_drawdown_pct", metrics.get("max_drawdown_pct", 100), 25, 15, "最大回撤"),
            ("win_rate_pct", metrics.get("win_rate_pct", 0), 40, 50, "胜率"),
            ("profit_factor", metrics.get("profit_factor", 0), 1.2, 1.5, "盈亏比"),
            ("calmar_ratio", metrics.get("calmar_ratio", 0), 0.3, 0.5, "卡尔玛比率"),
            ("total_trades", metrics.get("total_trades", 0), 10, 20, "交易笔数"),
        ]

        for key, value, fail_thresh, warn_thresh, label in checks:
            if value < fail_thresh:
                failures.append(f"{label}: {value:.2f} (要求 ≥ {fail_thresh})")
            elif value < warn_thresh:
                warnings.append(f"{label}: {value:.2f} (建议 ≥ {warn_thresh})")

        # 检查是否有止损机制
        has_stop_loss = any(
            kw in str(strategy_info).lower()
            for kw in ["stop_loss", "stop loss", "止损", "stoploss"]
        )
        if not has_stop_loss:
            warnings.append("策略未明确包含止损机制")

        return {
            "failures": failures,
            "warnings": warnings,
            "passes_hard_checks": len(failures) == 0,
        }

    def _build_risk_prompt(
        self,
        result: BacktestResult,
        metrics: dict,
        strategy_info: dict,
        factors: list,
        hard_checks: dict,
    ) -> str:
        """构建风控评估 prompt"""
        factor_names = [f.get("name", "?") for f in factors[:5]]

        prompt = f"""## Risk Assessment Task

### Strategy Info
- Name: {strategy_info.get('strategy_name', 'Unknown')}
- Type: {strategy_info.get('strategy_type', 'Unknown')}
- Key Factors Used: {', '.join(factor_names)}
- Rationale: {strategy_info.get('rationale', 'N/A')[:500]}

### Backtest Performance Metrics
```
Total Return:      {metrics.get('total_return_pct', 0):.2f}%
Annual Return:     {metrics.get('annual_return_pct', 0):.2f}%
Benchmark Return:  {metrics.get('benchmark_return_pct', 0):.2f}%
Excess Return:     {metrics.get('excess_return_pct', 0):.2f}%
Annual Volatility: {metrics.get('annual_volatility_pct', 0):.2f}%
Max Drawdown:      {metrics.get('max_drawdown_pct', 0):.2f}% (lasted {result.max_drawdown_days} days)
Sharpe Ratio:      {metrics.get('sharpe_ratio', 0):.2f}
Sortino Ratio:     {metrics.get('sortino_ratio', 0):.2f}
Calmar Ratio:      {metrics.get('calmar_ratio', 0):.2f}
Total Trades:      {metrics.get('total_trades', 0)}
Win Rate:          {metrics.get('win_rate_pct', 0):.2f}%
Avg Win:           {metrics.get('avg_win_pct', 0):.4f}%
Avg Loss:          {metrics.get('avg_loss_pct', 0):.4f}%
Profit Factor:     {metrics.get('profit_factor', 0):.2f}
```

### Automated Hard Checks
Failures: {hard_checks.get('failures', [])}
Warnings: {hard_checks.get('warnings', [])}

Please conduct a thorough risk assessment and return the JSON report.
"""
        return prompt

    def _merge_verdict(self, risk_report: dict, hard_checks: dict) -> dict:
        """合并 AI 评估和硬指标检查"""
        ai_score = risk_report.get("overall_score", 70)
        ai_verdict = risk_report.get("verdict", "CONDITIONAL_PASS")

        # 硬指标 FAIL → 最终 FAIL
        if not hard_checks["passes_hard_checks"]:
            final_verdict = "FAIL"
            ai_score = min(ai_score, 40)
        else:
            final_verdict = ai_verdict
            # 有 warning 降级
            if hard_checks.get("warnings") and ai_verdict == "PASS":
                final_verdict = "CONDITIONAL_PASS"

        return {
            **risk_report,
            "final_verdict": final_verdict,
            "overall_score": ai_score,
            "hard_check_failures": hard_checks["failures"],
            "hard_check_warnings": hard_checks["warnings"],
        }
