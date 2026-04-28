"""
编排器 — 多 Agent 流水线串联
因子解析 → 策略推理 → 回测执行 → 风控校验
"""

import os
import logging
import json
import pandas as pd
from datetime import datetime
from typing import Optional

from config.settings import config as cfg
from data.fetcher import fetch_daily_kline, fetch_index_kline, clean_data, data_summary
from agents.factor_agent import FactorAgent
from agents.strategy_agent import StrategyAgent
from agents.backtest_agent import BacktestAgent
from agents.risk_agent import RiskAgent
from backtest.engine import BacktestResult

log = logging.getLogger(__name__)


class Orchestrator:
    """
    多 Agent 编排器 — 串联 4 个 Agent 完成全流程自动化
    """

    def __init__(self):
        self.factor_agent = FactorAgent()
        self.strategy_agent = StrategyAgent()
        self.backtest_agent = BacktestAgent()
        self.risk_agent = RiskAgent()

    # ── 主流程 ──────────────────────────────────────────────────

    def run(self, symbol: str, name: str = "", years: int = None) -> dict:
        """
        一键运行完整流水线。

        symbol: 股票代码 (如 '600519')
        name: 股票名称 (可选)
        years: 回测年数 (默认从配置取)

        返回完整结果字典
        """
        if years is None:
            years = cfg.data.default_years

        log.info("=" * 70)
        log.info(f"🚀 多 Agent 量化投研流水线启动: {symbol} {name}")
        log.info("=" * 70)

        pipeline_result = {
            "meta": {
                "symbol": symbol,
                "name": name,
                "timestamp": datetime.now().isoformat(),
                "years": years,
            },
            "stages": {},
        }

        # ── Stage 1: 数据获取 ──────────────────────────────────
        log.info("\n📊 Stage 1/4: 数据获取与预处理")

        try:
            df = fetch_daily_kline(symbol, years)
            df = clean_data(df)
            summary = data_summary(df, symbol)
            log.info(f"   ✓ 获取 {len(df)} 条数据 ({summary['date_range']})")

            # 拉取基准指数
            try:
                benchmark_df = fetch_index_kline(cfg.backtest.benchmark, years)
                benchmark_df = clean_data(benchmark_df)
                # 对齐日期
                benchmark_df = benchmark_df[benchmark_df["date"].isin(df["date"])]
                df_aligned = df[df["date"].isin(benchmark_df["date"])]
                log.info(f"   ✓ 基准指数对齐: {len(df_aligned)} 个交易日")
            except Exception as e:
                log.warning(f"   ⚠ 基准指数获取失败: {e}，跳过基准对比")
                benchmark_df = None
                df_aligned = df

            pipeline_result["stages"]["data"] = {"status": "ok", "summary": summary}

        except Exception as e:
            log.error(f"   ✗ 数据获取失败: {e}")
            pipeline_result["stages"]["data"] = {"status": "error", "error": str(e)}
            return pipeline_result

        # ── Stage 2: 因子解析 ──────────────────────────────────
        log.info("\n🔬 Stage 2/4: 因子解析 Agent 分析中...")

        try:
            factor_result = self.factor_agent.analyze(
                symbol=symbol,
                name=name or symbol,
                df=df_aligned,
                data_summary=summary,
            )
            factors = factor_result.get("factors", [])
            log.info(f"   ✓ 发现 {len(factors)} 个有效因子")
            for f in factors[:5]:
                log.info(f"     • {f.get('name', '?')} [{f.get('category', '?')}] IC≈{f.get('ic_estimate', 'N/A')}")
            if len(factors) > 5:
                log.info(f"     ... 还有 {len(factors) - 5} 个因子")

            pipeline_result["stages"]["factor"] = {"status": "ok", **factor_result}

        except Exception as e:
            log.error(f"   ✗ 因子分析失败: {e}")
            pipeline_result["stages"]["factor"] = {"status": "error", "error": str(e)}
            return pipeline_result

        # ── Stage 3: 策略生成 ──────────────────────────────────
        log.info("\n🧠 Stage 3/4: 策略推理 Agent 设计策略中...")

        try:
            strategy_result = self.strategy_agent.design_strategy(
                symbol=symbol,
                name=name or symbol,
                factors=factors,
                data_summary=summary,
                ranking_rationale=factor_result.get("ranking_rationale", ""),
            )
            log.info(f"   ✓ 策略: {strategy_result.get('strategy_name', 'Unknown')}")
            log.info(f"   类型: {strategy_result.get('strategy_type', 'Unknown')}")
            log.info(f"   参数: {json.dumps(strategy_result.get('params', {}), ensure_ascii=False)}")
            log.info(f"   代码长度: {len(strategy_result.get('code', ''))} 字符")

            # 保存策略代码
            strategy_code = strategy_result.get("code", "")
            code_path = os.path.join(
                cfg.output_dir, f"strategy_{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.py"
            )
            with open(code_path, "w") as f:
                f.write(f"# Strategy: {strategy_result.get('strategy_name', 'Unknown')}\n")
                f.write(f"# Symbol: {symbol}  Generated: {datetime.now().isoformat()}\n")
                f.write(f"# Type: {strategy_result.get('strategy_type', 'Unknown')}\n\n")
                f.write(strategy_code)
            log.info(f"   ✓ 策略代码已保存: {code_path}")

            pipeline_result["stages"]["strategy"] = {
                "status": "ok",
                "strategy_name": strategy_result.get("strategy_name"),
                "strategy_type": strategy_result.get("strategy_type"),
                "code_path": code_path,
                "params": strategy_result.get("params", {}),
                "code": strategy_code,
            }

        except Exception as e:
            log.error(f"   ✗ 策略生成失败: {e}")
            pipeline_result["stages"]["strategy"] = {"status": "error", "error": str(e)}
            return pipeline_result

        # ── Stage 4: 回测执行 ──────────────────────────────────
        log.info("\n⚡ Stage 4a/4: 回测执行 Agent 运行中...")

        try:
            backtest_result: BacktestResult = self.backtest_agent.execute(
                df=df_aligned,
                strategy_code=strategy_code,
                params=strategy_result.get("params", {}),
                strategy_name=strategy_result.get("strategy_name", ""),
                benchmark_df=benchmark_df,
            )

            # 记录关键指标
            from backtest.engine import compute_metrics_summary
            metrics = compute_metrics_summary(backtest_result)
            log.info(f"   ✓ 总收益: {metrics['total_return_pct']:.2f}%")
            log.info(f"   ✓ 夏普比率: {metrics['sharpe_ratio']:.2f}")
            log.info(f"   ✓ 最大回撤: {metrics['max_drawdown_pct']:.2f}%")
            log.info(f"   ✓ 胜率: {metrics['win_rate_pct']:.2f}%")

            # AI 解读
            try:
                interpretation = self.backtest_agent.interpret(backtest_result)
                log.info(f"   📝 AI 解读:\n{interpretation}")
            except Exception as e:
                log.warning(f"   ⚠ AI 解读失败: {e}")
                interpretation = "AI 解读不可用"

            pipeline_result["stages"]["backtest"] = {
                "status": "ok",
                "metrics": metrics,
                "interpretation": interpretation,
            }

        except Exception as e:
            log.error(f"   ✗ 回测执行失败: {e}")
            pipeline_result["stages"]["backtest"] = {"status": "error", "error": str(e)}
            return pipeline_result

        # ── Stage 5: 风控校验 ──────────────────────────────────
        log.info("\n🛡️  Stage 4b/4: 风控校验 Agent 评估中...")

        try:
            risk_result = self.risk_agent.evaluate(
                result=backtest_result,
                strategy_info=strategy_result,
                factors=factors,
            )
            verdict = risk_result.get("final_verdict", "UNKNOWN")
            score = risk_result.get("overall_score", 0)
            risk_level = risk_result.get("risk_level", "UNKNOWN")

            log.info(f"   ✓ 风控结论: {verdict} (评分: {score}, 风险: {risk_level})")

            if risk_result.get("strengths"):
                log.info("   优势:")
                for s in risk_result["strengths"][:3]:
                    log.info(f"     + {s}")

            if risk_result.get("weaknesses"):
                log.info("   劣势:")
                for w in risk_result["weaknesses"][:3]:
                    log.info(f"     - {w}")

            pipeline_result["stages"]["risk"] = {"status": "ok", **risk_result}

        except Exception as e:
            log.error(f"   ✗ 风控评估失败: {e}")
            pipeline_result["stages"]["risk"] = {"status": "error", "error": str(e)}

        # ── 汇总 ────────────────────────────────────────────────
        self._print_summary(pipeline_result)
        return pipeline_result

    def _print_summary(self, result: dict):
        """打印最终汇总"""
        meta = result["meta"]
        stages = result["stages"]

        log.info("\n" + "=" * 70)
        log.info("📋 多 Agent 量化投研流水线 — 最终报告")
        log.info("=" * 70)
        log.info(f"  标的: {meta['symbol']} ({meta['name']})")
        log.info(f"  时间: {meta['timestamp']}")
        log.info(f"  回测年数: {meta['years']}")

        # 各阶段状态
        for stage_name, label in [
            ("data", "数据获取"),
            ("factor", "因子解析"),
            ("strategy", "策略生成"),
            ("backtest", "回测执行"),
            ("risk", "风控校验"),
        ]:
            s = stages.get(stage_name, {})
            status = s.get("status", "unknown")
            icon = "✓" if status == "ok" else "✗"
            log.info(f"  {icon} {label}: {status}")

        # 关键指标
        bt = stages.get("backtest", {})
        if bt.get("metrics"):
            m = bt["metrics"]
            log.info(f"\n  📊 核心指标:")
            log.info(f"    总收益率:   {m['total_return_pct']:.2f}%")
            log.info(f"    年化收益:   {m['annual_return_pct']:.2f}%")
            log.info(f"    夏普比率:   {m['sharpe_ratio']:.2f}")
            log.info(f"    最大回撤:   {m['max_drawdown_pct']:.2f}%")
            log.info(f"    胜率:       {m['win_rate_pct']:.2f}%")
            log.info(f"    交易笔数:   {m['total_trades']}")

        # 风控结论
        risk = stages.get("risk", {})
        if risk.get("final_verdict"):
            log.info(f"\n  🛡️ 风控结论: {risk['final_verdict']} (评分: {risk.get('overall_score', 'N/A')})")
            recs = risk.get("recommendations", [])
            if recs:
                log.info(f"  💡 改进建议:")
                for r in recs[:5]:
                    log.info(f"    • {r}")

        log.info("=" * 70)
