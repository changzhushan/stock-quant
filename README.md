# 股票量化交易系统

> 基于 Python 的 A 股量化回测与分析平台，支持多数据源、多策略、组合优化。

## 功能模块

| 模块 | 说明 |
|------|------|
| `src/data` | 数据获取（akshare/yfinance/tushare）、处理、缓存 |
| `src/strategy` | 策略开发（均线交叉、RSI、MACD、布林带、ML 策略） |
| `src/backtest` | 回测引擎（含手续费、滑点、绩效指标） |
| `src/risk` | 投资组合优化（最大化夏普、最小方差） |
| `src/execution` | 交易模拟器 |
| `src/recommendation` | 股票筛选与推荐 |
| `src/utils` | 配置管理、日志 |

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行示例

```bash
# 完整示例
python cli.py demo

# 获取数据
python cli.py fetch --symbols 000001,000002 --start 2023-01-01 --end 2023-12-31

# 运行回测
python cli.py backtest --symbols 000001 --start 2023-01-01 --end 2023-12-31

# 选股筛选
python cli.py screen

# 组合优化
python cli.py optimize --symbols 000001,000002,000333
```

### 回测结果指标

- 总收益率 / 年化收益率
- 夏普比率 / 索提诺比率 / 卡尔玛比率
- 最大回撤
- 胜率 / 盈亏比
- Alpha / Beta

## 项目结构

```
股票量化/
├── cli.py                  # 统一命令行入口
├── Dockerfile              # Docker 容器化
├── docker-compose.yml      # Docker Compose
├── requirements.txt        # Python 依赖
├── config/                 # 配置文件
├── data/                   # 数据缓存
├── logs/                   # 日志
├── notebooks/              # Jupyter 笔记本
├── src/                    # 源代码
│   ├── backtest/           # 回测引擎
│   ├── data/               # 数据层
│   ├── execution/          # 交易执行
│   ├── recommendation/     # 推荐系统
│   ├── risk/               # 风险管理
│   ├── strategy/           # 策略库
│   └── utils/              # 工具
├── tests/                  # 测试
└── venv/                   # 虚拟环境
```

## 数据源

- **akshare** — 免费 A 股数据（默认）
- **yfinance** — Yahoo Finance（美股/港股）
- **tushare** — Tushare Pro（需 Token）

## 许可证

MIT
