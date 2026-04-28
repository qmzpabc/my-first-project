"""
全局配置 — DeepSeek API、回测参数、路径管理
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

# ── 项目根目录 ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class DeepSeekConfig:
    """DeepSeek API 配置"""
    api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    max_tokens: int = 4096
    temperature: float = 0.3          # 量化场景用低温度保证一致性
    timeout: int = 120


@dataclass
class DataConfig:
    """数据配置"""
    cache_dir: str = os.path.join(PROJECT_ROOT, "data", "cache")
    # 默认拉取年数
    default_years: int = 3
    # A股交易成本
    commission: float = 0.0003        # 佣金 0.03%
    stamp_tax: float = 0.001          # 印花税 0.1% (卖出)
    slippage: float = 0.001           # 滑点 0.1%
    min_commission: float = 5.0       # 最低佣金 5 元


@dataclass
class BacktestConfig:
    """回测配置"""
    initial_capital: float = 1_000_000  # 初始资金 100 万
    benchmark: str = "000300"           # 基准指数：沪深300
    position_size_pct: float = 0.2      # 单次仓位上限 20%
    max_positions: int = 5              # 最大同时持仓数
    # 风控参数
    max_drawdown_limit: float = 0.25    # 最大回撤 25% 触发熔断
    stop_loss_pct: float = 0.08         # 个股止损 8%
    take_profit_pct: float = 0.30       # 个股止盈 30%


@dataclass
class AgentConfig:
    """Agent 配置"""
    max_retries: int = 3              # API 调用重试
    retry_delay: int = 3              # 重试间隔(秒)
    # 因子解析
    min_factor_ic: float = 0.02       # 最小 IC 值
    max_factors: int = 20             # 最多保留因子数
    # 风控
    require_stop_loss: bool = True
    require_position_limits: bool = True


@dataclass
class Config:
    """总配置"""
    deepseek: DeepSeekConfig = field(default_factory=DeepSeekConfig)
    data: DataConfig = field(default_factory=DataConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    # 输出目录
    output_dir: str = os.path.join(PROJECT_ROOT, "output")
    log_dir: str = os.path.join(PROJECT_ROOT, "output", "logs")
    report_dir: str = os.path.join(PROJECT_ROOT, "output", "reports")


# 全局单例
config = Config()

# 确保目录存在
for d in [config.data.cache_dir, config.output_dir, config.log_dir, config.report_dir]:
    os.makedirs(d, exist_ok=True)
