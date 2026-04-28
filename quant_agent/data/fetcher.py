"""
数据获取模块 — 基于 akshare 的 A 股行情数据拉取与缓存
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional
import logging

from config.settings import config as cfg

log = logging.getLogger(__name__)


# ── 数据拉取 ──────────────────────────────────────────────────

def fetch_daily_kline(symbol: str, years: int = None) -> pd.DataFrame:
    """
    拉取 A 股日线行情（前复权）。
    symbol: 股票代码，如 '600519' 或 '000001'
    years: 拉取年数，默认取配置值
    返回 DataFrame: date/open/high/low/close/volume/amount/...
    """
    if years is None:
        years = cfg.data.default_years

    start_date = (datetime.now() - timedelta(days=years * 365)).strftime("%Y%m%d")
    end_date = datetime.now().strftime("%Y%m%d")

    import akshare as ak
    import time

    for attempt in range(1, 4):
        try:
            df = ak.stock_zh_a_hist(
                symbol=symbol, period="daily",
                start_date=start_date, end_date=end_date,
                adjust="qfq"  # 前复权
            )
            break
        except Exception as e:
            if attempt < 3:
                log.warning(f"akshare 请求失败 (attempt {attempt}/3): {e}，重试...")
                time.sleep(3 * attempt)
            else:
                raise

    if df is None or df.empty:
        raise ValueError(f"未获取到股票 {symbol} 的行情数据")

    # 标准化列名
    col_map = {
        "日期": "date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume",
        "成交额": "amount", "振幅": "amplitude", "涨跌幅": "pct_change",
        "涨跌额": "change", "换手率": "turnover"
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # 确保必要列存在
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in df.columns:
            raise ValueError(f"缺少必要列: {col}")

    log.info(f"拉取 {symbol} 日线数据: {len(df)} 条 ({df['date'].min().date()} ~ {df['date'].max().date()})")
    return df


def fetch_index_kline(symbol: str = "000300", years: int = None) -> pd.DataFrame:
    """拉取指数日线行情（如沪深300）"""
    return fetch_daily_kline(symbol, years)


def fetch_multiple_stocks(symbols: list, years: int = None) -> dict:
    """批量拉取多只股票数据"""
    result = {}
    for sym in symbols:
        try:
            result[sym] = fetch_daily_kline(sym, years)
        except Exception as e:
            log.warning(f"拉取 {sym} 失败: {e}")
    return result


# ── 数据预处理 ────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """清洗数据：去重、处理缺失值"""
    df = df.drop_duplicates(subset=["date"]).copy()
    # 前向填充少量缺失
    df[["open", "high", "low", "close", "volume"]] = (
        df[["open", "high", "low", "close", "volume"]].ffill()
    )
    # 删除仍缺失的行
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    return df.reset_index(drop=True)


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """计算收益率"""
    df = df.copy()
    df["return_1d"] = df["close"].pct_change()           # 日收益率
    df["return_5d"] = df["close"].pct_change(5)          # 5日收益率
    df["return_20d"] = df["close"].pct_change(20)        # 20日收益率
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    return df


def train_test_split(df: pd.DataFrame, test_ratio: float = 0.2) -> tuple:
    """按时间顺序切分训练/测试集"""
    split_idx = int(len(df) * (1 - test_ratio))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    log.info(f"数据切分: 训练集 {len(train)} 条, 测试集 {len(test)} 条")
    return train, test


# ── 数据摘要（供 Agent 使用）────────────────────────────────

def data_summary(df: pd.DataFrame, symbol: str = "") -> dict:
    """生成数据摘要，供 Agent 理解数据特征"""
    if df is None or df.empty:
        return {"error": "无数据"}

    recent = df.iloc[-252:] if len(df) > 252 else df  # 近一年

    summary = {
        "symbol": symbol,
        "date_range": f"{df['date'].min().date()} ~ {df['date'].max().date()}",
        "total_rows": len(df),
        "close_stats": {
            "latest": float(df["close"].iloc[-1]),
            "mean": float(recent["close"].mean()),
            "max": float(recent["close"].max()),
            "min": float(recent["close"].min()),
        },
        "return_stats": {
            "total_return_pct": float((df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100),
            "annual_volatility_pct": float(recent["close"].pct_change().std() * np.sqrt(252) * 100),
            "max_drawdown_pct": float(_max_drawdown(recent["close"]) * 100),
        },
        "volume_stats": {
            "avg_daily_volume": float(recent["volume"].mean()),
            "avg_daily_amount": float(recent.get("amount", pd.Series(0)).mean()),
        },
    }
    return summary


def _max_drawdown(series: pd.Series) -> float:
    """计算最大回撤"""
    peak = series.expanding().max()
    dd = (series - peak) / peak
    return abs(float(dd.min()))
