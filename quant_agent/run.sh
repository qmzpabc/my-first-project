#!/bin/bash
# ==============================================================
# Quant Agent — 一键启动脚本
# 基于 DeepSeek 的多 AI Agent 量化策略研究与回测自动化工具
# ==============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

echo -e "${CYAN}"
echo "╔══════════════════════════════════════════════════════════╗"
echo "║   Quant Agent — Multi-AI Quantitative Trading System    ║"
echo "║   DeepSeek × 4 Agents: Factor → Strategy → Backtest → Risk  ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# ── 检查 Python ──
PYTHON="python3"
if ! command -v $PYTHON &> /dev/null; then
    PYTHON="python"
    if ! command -v $PYTHON &> /dev/null; then
        echo -e "${RED}❌ Python not found!${NC}"
        exit 1
    fi
fi
echo -e "${GREEN}✓${NC} Python: $($PYTHON --version)"

# ── 虚拟环境 ──
if [ ! -d ".venv" ]; then
    echo -e "${YELLOW}📦 Creating virtual environment...${NC}"
    $PYTHON -m venv .venv
fi
source .venv/bin/activate
echo -e "${GREEN}✓${NC} Virtual environment activated"

# ── 安装依赖 ──
if [ ! -f ".deps_installed" ]; then
    echo -e "${YELLOW}📦 Installing dependencies...${NC}"
    pip install -q --upgrade pip
    pip install -q -r requirements.txt
    touch .deps_installed
    echo -e "${GREEN}✓${NC} Dependencies installed"
else
    echo -e "${GREEN}✓${NC} Dependencies already installed"
fi

# ── 检查 .env ──
if [ ! -f ".env" ]; then
    echo ""
    echo -e "${RED}⚠️  .env file not found!${NC}"
    echo ""
    echo "  Copy .env.example to .env and set your DeepSeek API key:"
    echo -e "  ${YELLOW}cp .env.example .env${NC}"
    echo "  Then edit .env with your key:"
    echo -e "  ${YELLOW}DEEPSEEK_API_KEY=sk-your-actual-key${NC}"
    echo ""
    exit 1
fi

# ── 运行 ──
echo ""
echo -e "${CYAN}🚀 Starting Quant Agent Pipeline...${NC}"
echo ""

# 解析参数
if [ $# -eq 0 ]; then
    echo "Usage:"
    echo "  ./run.sh --symbol 600519              # Single stock"
    echo "  ./run.sh --symbol 600519 --name 贵州茅台 # With name"
    echo "  ./run.sh --symbol 600519 --years 5     # Custom years"
    echo "  ./run.sh --batch 600519,000001,000858  # Batch mode"
    echo "  ./run.sh --status                      # Check environment"
    echo ""
    exit 0
fi

# 转发参数到 main.py
if [ "$1" = "--batch" ]; then
    $PYTHON main.py batch --symbols "$2" "${@:3}"
elif [ "$1" = "--status" ]; then
    $PYTHON main.py status
elif [ "$1" = "--symbol" ]; then
    SYMBOL="$2"
    shift 2
    $PYTHON main.py run --symbol "$SYMBOL" "$@"
else
    echo -e "${RED}Unknown option: $1${NC}"
    echo "Use --symbol, --batch, or --status"
    exit 1
fi

echo ""
echo -e "${GREEN}✅ Done!${NC}"
echo -e "Reports saved to: ${CYAN}$SCRIPT_DIR/output/reports/${NC}"
