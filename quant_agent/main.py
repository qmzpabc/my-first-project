#!/usr/bin/env python3
"""
Quant Agent — 基于 DeepSeek 的多 AI Agent 量化策略研究与回测自动化工具

用法:
    python main.py run --symbol 600519                    # 单个股票全流程
    python main.py run --symbol 600519 --name 贵州茅台      # 带名称
    python main.py run --symbol 600519 --years 5           # 指定回测年数
    python main.py batch --symbols 600519,000001,000858   # 批量运行
"""

import argparse
import logging
import sys
import os

# 确保项目根目录在 path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import config as cfg
from orchestrator import Orchestrator
from report.generator import generate_markdown_report, generate_json_report
from backtest.visualizer import plot_backtest
from data.fetcher import fetch_daily_kline, clean_data, data_summary


def setup_logging(verbose: bool = False):
    """配置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s | %(levelname)-8s | %(message)s"
    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(
                os.path.join(cfg.log_dir, "quant_agent.log"),
                encoding="utf-8",
            ),
        ],
    )


def cmd_run(args):
    """运行完整流水线"""
    setup_logging(args.verbose)
    log = logging.getLogger(__name__)

    # 检查 API Key
    if not cfg.deepseek.api_key:
        log.error("❌ 未设置 DEEPSEEK_API_KEY 环境变量！")
        log.error("   请在 .env 文件中设置: DEEPSEEK_API_KEY=sk-xxx")
        log.error("   或在环境中: export DEEPSEEK_API_KEY=sk-xxx")
        sys.exit(1)

    # 如果指定了 name，先用数据获取验证
    name = args.name or ""

    # 运行流水线
    orch = Orchestrator()
    result = orch.run(symbol=args.symbol, name=name, years=args.years)

    # 生成报告
    log.info("\n📝 生成报告...")

    # Markdown 报告
    md_path = generate_markdown_report(result)
    log.info(f"   ✅ Markdown 报告: {md_path}")

    # JSON 报告
    import json
    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(cfg.report_dir, f"report_{args.symbol}_{ts}.json")
    generate_json_report(result, json_path)
    log.info(f"   ✅ JSON 报告: {json_path}")

    # 可视化
    bt_stage = result.get("stages", {}).get("backtest", {})
    if bt_stage.get("status") == "ok" and bt_stage.get("metrics"):
        log.info("\n📈 生成图表...")
        try:
            # 重新获取数据用于绘图
            df = fetch_daily_kline(args.symbol, args.years or cfg.data.default_years)
            df = clean_data(df)

            # 重建 BacktestResult
            from backtest.engine import BacktestResult
            import pandas as pd

            metrics = bt_stage["metrics"]
            br = BacktestResult(
                total_return_pct=metrics["total_return_pct"],
                annual_return_pct=metrics["annual_return_pct"],
                sharpe_ratio=metrics["sharpe_ratio"],
                max_drawdown_pct=metrics["max_drawdown_pct"],
                win_rate_pct=metrics["win_rate_pct"],
                total_trades=metrics["total_trades"],
                strategy_name=result["stages"]["strategy"].get("strategy_name", ""),
                symbol=args.symbol,
                equity_curve=pd.Series(),  # placeholder
                trade_log=pd.DataFrame(),
            )

            chart_path = os.path.join(cfg.output_dir, f"chart_{args.symbol}_{ts}.png")
            plot_backtest(br, df, chart_path)
            log.info(f"   ✅ 图表: {chart_path}")
        except Exception as e:
            log.warning(f"   ⚠ 图表生成失败: {e}")

    log.info(f"\n🎉 完成！报告目录: {cfg.report_dir}")
    return result


def cmd_batch(args):
    """批量运行"""
    setup_logging(args.verbose)
    log = logging.getLogger(__name__)

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]

    log.info(f"📊 批量模式: {len(symbols)} 只股票")
    results = {}

    for i, sym in enumerate(symbols, 1):
        log.info(f"\n{'='*50}")
        log.info(f"[{i}/{len(symbols)}] 处理 {sym}")
        log.info(f"{'='*50}")

        orch = Orchestrator()
        try:
            result = orch.run(symbol=sym, years=args.years)

            # 生成报告
            md_path = generate_markdown_report(result)
            ts = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S")
            json_path = os.path.join(cfg.report_dir, f"report_{sym}_{ts}.json")
            generate_json_report(result, json_path)

            results[sym] = {"status": "ok", "report": md_path}

        except Exception as e:
            log.error(f"❌ {sym} 失败: {e}")
            results[sym] = {"status": "error", "error": str(e)}

    # 批量汇总
    log.info(f"\n{'='*50}")
    log.info(f"📊 批量运行完成")
    log.info(f"{'='*50}")
    for sym, r in results.items():
        icon = "✅" if r["status"] == "ok" else "❌"
        log.info(f"  {icon} {sym}: {r['status']}")
        if r.get("report"):
            log.info(f"     报告: {r['report']}")

    return results


def cmd_status(args):
    """检查环境状态"""
    print("🔍 Quant Agent 环境检查")
    print("=" * 50)

    # Python version
    print(f"Python: {sys.version}")

    # API Key
    api_key = cfg.deepseek.api_key
    if api_key:
        print(f"DeepSeek API Key: ✅ (sk-...{api_key[-8:]})")
    else:
        print("DeepSeek API Key: ❌ 未设置！")

    # Dependencies
    deps = ["pandas", "numpy", "akshare", "openai", "matplotlib", "ta", "scipy"]
    for dep in deps:
        try:
            __import__(dep)
            print(f"  {dep}: ✅")
        except ImportError:
            print(f"  {dep}: ❌ 未安装")

    # Directories
    for d in ["cache_dir", "output_dir", "log_dir", "report_dir"]:
        path = getattr(cfg.data if d == "cache_dir" else cfg, d, "")
        exists = os.path.exists(path) if path else False
        print(f"  {d}: {'✅' if exists else '❌'} {path}")

    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description="Quant Agent — 基于 DeepSeek 的多 AI Agent 量化投研工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py run --symbol 600519
  python main.py run --symbol 600519 --name 贵州茅台 --years 5
  python main.py batch --symbols 600519,000001,000858
  python main.py status
        """,
    )

    sub = parser.add_subparsers(dest="command", help="子命令")

    # run
    p_run = sub.add_parser("run", help="运行单只股票完整流水线")
    p_run.add_argument("--symbol", "-s", required=True, help="股票代码 (如 600519)")
    p_run.add_argument("--name", "-n", default="", help="股票名称 (可选)")
    p_run.add_argument("--years", "-y", type=int, default=None, help="回测年数")
    p_run.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    p_run.set_defaults(func=cmd_run)

    # batch
    p_batch = sub.add_parser("batch", help="批量运行多只股票")
    p_batch.add_argument("--symbols", "-s", required=True, help="逗号分隔的股票代码")
    p_batch.add_argument("--years", "-y", type=int, default=None, help="回测年数")
    p_batch.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    p_batch.set_defaults(func=cmd_batch)

    # status
    p_status = sub.add_parser("status", help="检查环境状态")
    p_status.set_defaults(func=cmd_status)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
    else:
        args.func(args)


if __name__ == "__main__":
    main()
