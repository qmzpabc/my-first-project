"""
报告生成器 — 标准化报告输出（Markdown + JSON）
"""

import os
import json
import logging
from datetime import datetime
from typing import Optional

from backtest.engine import BacktestResult, compute_metrics_summary

log = logging.getLogger(__name__)


def generate_markdown_report(
    pipeline_result: dict,
    backtest_result: Optional[BacktestResult] = None,
    chart_path: str = "",
) -> str:
    """
    生成 Markdown 格式的完整量化策略报告。

    返回报告文件路径。
    """
    meta = pipeline_result.get("meta", {})
    stages = pipeline_result.get("stages", {})
    symbol = meta.get("symbol", "?")
    name = meta.get("name", symbol)

    report = []
    report.append(f"# 🏦 量化策略研究报告")
    report.append(f"")
    report.append(f"**标的**: {symbol} ({name})  |  **生成时间**: {meta.get('timestamp', 'N/A')}  |  **回测年数**: {meta.get('years', 'N/A')}")
    report.append(f"")
    report.append(f"---")

    # ── 策略概要 ──────────────────────────────────────────────
    strat = stages.get("strategy", {})
    if strat.get("status") == "ok":
        report.append(f"## 🧠 策略概要")
        report.append(f"")
        report.append(f"| 项目 | 内容 |")
        report.append(f"|------|------|")
        report.append(f"| 策略名称 | {strat.get('strategy_name', 'N/A')} |")
        report.append(f"| 策略类型 | {strat.get('strategy_type', 'N/A')} |")
        report.append(f"| 参数 | `{json.dumps(strat.get('params', {}), ensure_ascii=False)}` |")
        report.append(f"")

    # ── 因子分析 ──────────────────────────────────────────────
    factor = stages.get("factor", {})
    if factor.get("status") == "ok" and factor.get("factors"):
        report.append(f"## 🔬 因子分析")
        report.append(f"")
        report.append(f"| # | 因子 | 类别 | 方向 | IC 估计 |")
        report.append(f"|---|------|------|------|---------|")
        for i, f in enumerate(factor["factors"][:10], 1):
            report.append(f"| {i} | {f.get('name', '?')} | {f.get('category', '?')} | {f.get('direction', '?')} | {f.get('ic_estimate', 'N/A')} |")
        if factor.get("ranking_rationale"):
            report.append(f"")
            report.append(f"> {factor['ranking_rationale']}")
        report.append(f"")

    # ── 回测结果 ──────────────────────────────────────────────
    bt = stages.get("backtest", {})
    if bt.get("status") == "ok" and bt.get("metrics"):
        m = bt["metrics"]
        report.append(f"## 📊 回测绩效")
        report.append(f"")

        # 收益
        report.append(f"### 收益指标")
        report.append(f"| 指标 | 数值 |")
        report.append(f"|------|------|")
        report.append(f"| 总收益率 | {m['total_return_pct']:.2f}% |")
        report.append(f"| 年化收益率 | {m['annual_return_pct']:.2f}% |")
        report.append(f"| 基准收益率 | {m['benchmark_return_pct']:.2f}% |")
        report.append(f"| 超额收益 | {m['excess_return_pct']:.2f}% |")
        report.append(f"")

        # 风险
        report.append(f"### 风险指标")
        report.append(f"| 指标 | 数值 |")
        report.append(f"|------|------|")
        report.append(f"| 年化波动率 | {m['annual_volatility_pct']:.2f}% |")
        report.append(f"| 最大回撤 | {m['max_drawdown_pct']:.2f}% |")
        report.append(f"| 夏普比率 | {m['sharpe_ratio']:.2f} |")
        report.append(f"| 索提诺比率 | {m['sortino_ratio']:.2f} |")
        report.append(f"| 卡尔玛比率 | {m['calmar_ratio']:.2f} |")
        report.append(f"")

        # 交易
        report.append(f"### 交易统计")
        report.append(f"| 指标 | 数值 |")
        report.append(f"|------|------|")
        report.append(f"| 总交易笔数 | {m['total_trades']} |")
        report.append(f"| 胜率 | {m['win_rate_pct']:.2f}% |")
        report.append(f"| 平均盈利 | {m['avg_win_pct']:.4f}% |")
        report.append(f"| 平均亏损 | {m['avg_loss_pct']:.4f}% |")
        report.append(f"| 盈亏比 | {m['profit_factor']:.2f} |")
        report.append(f"")

        if bt.get("interpretation"):
            report.append(f"### AI 解读")
            report.append(f"")
            report.append(bt["interpretation"])
            report.append(f"")

    # ── 风控评估 ──────────────────────────────────────────────
    risk = stages.get("risk", {})
    if risk.get("status") == "ok":
        verdict = risk.get("final_verdict", "N/A")
        score = risk.get("overall_score", 0)
        risk_level = risk.get("risk_level", "N/A")

        verdict_icon = {"PASS": "✅", "CONDITIONAL_PASS": "⚠️", "FAIL": "❌"}.get(verdict, "❓")
        report.append(f"## 🛡️ 风控评估")
        report.append(f"")
        report.append(f"| 项目 | 结果 |")
        report.append(f"|------|------|")
        report.append(f"| 最终结论 | {verdict_icon} **{verdict}** |")
        report.append(f"| 综合评分 | {score}/100 |")
        report.append(f"| 风险等级 | {risk_level} |")
        report.append(f"")

        if risk.get("strengths"):
            report.append(f"### ✅ 优势")
            for s in risk["strengths"]:
                report.append(f"- {s}")
            report.append(f"")

        if risk.get("weaknesses"):
            report.append(f"### ⚠️ 劣势")
            for w in risk["weaknesses"]:
                report.append(f"- {w}")
            report.append(f"")

        if risk.get("recommendations"):
            report.append(f"### 💡 改进建议")
            for r in risk["recommendations"]:
                report.append(f"- {r}")
            report.append(f"")

    # ── 图表 ──────────────────────────────────────────────────
    if chart_path and os.path.exists(chart_path):
        report.append(f"## 📈 可视化")
        report.append(f"")
        report.append(f"![回测图表]({os.path.basename(chart_path)})")
        report.append(f"")

    # ── 操作信息 ──────────────────────────────────────────────
    report.append(f"---")
    report.append(f"")
    report.append(f"*报告由 DeepSeek Multi-Agent 量化投研系统自动生成*")
    report.append(f"")
    report.append(f"**流水线状态**:")
    for stage_name, label in [("data", "数据获取"), ("factor", "因子解析"),
                               ("strategy", "策略生成"), ("backtest", "回测执行"),
                               ("risk", "风控校验")]:
        s = stages.get(stage_name, {})
        icon = "✅" if s.get("status") == "ok" else "❌"
        report.append(f"- {icon} {label}")

    report_text = "\n".join(report)

    # 保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "output", "reports", f"report_{symbol}_{timestamp}.md",
    )
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    log.info(f"报告已生成: {report_path}")
    return report_path


def generate_json_report(pipeline_result: dict, output_path: str) -> str:
    """生成 JSON 格式的完整报告"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(pipeline_result, f, ensure_ascii=False, indent=2, default=str)
    log.info(f"JSON 报告已保存: {output_path}")
    return output_path
