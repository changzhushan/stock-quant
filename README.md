# 股票量化交易分析系统

一个可落地执行的股票量化交易分析系统，包含数据获取、策略开发、回测、风险管理和模拟交易等功能。

## 功能特点

- **数据获取**: 支持多种数据源（akshare、yfinance等），实时和历史数据
- **数据处理**: 数据清洗、复权、特征工程
- **策略开发**: 技术指标计算、信号生成、策略模板
- **机器学习策略**: 基于随机森林和LSTM的预测模型，特征工程自动化
- **回测引擎**: 基于backtrader的多周期回测，支持自定义手续费、滑点
- **风险管理**: 投资组合优化、风险指标计算（VaR、CVaR等）
- **模拟交易**: 模拟实时交易，支持日志记录和绩效分析
- **可视化**: 收益曲线、持仓分析、风险指标可视化
- **推荐系统**: 每周股票推荐，支持机器学习增强筛选

## 项目结构

```
.
├── data/                    # 数据目录
│   ├── raw/                # 原始数据
│   ├── processed/          # 处理后的数据
│   └── cache/              # 缓存数据
├── src/                    # 源代码
│   ├── data/               # 数据获取和存储模块
│   ├── strategy/           # 策略开发模块（包含传统策略和机器学习策略）
│   ├── recommendation/     # 股票推荐系统模块（支持机器学习增强）
│   ├── backtest/           # 回测引擎模块
│   ├── risk/               # 风险管理模块
│   ├── execution/          # 交易执行模块
│   └── utils/              # 工具函数
├── config/                 # 配置文件
├── notebooks/              # Jupyter Notebook分析
├── tests/                  # 测试代码
├── logs/                   # 日志文件
├── docs/                   # 文档
├── requirements.txt        # Python依赖
└── README.md              # 项目说明
```

## 快速开始

### 1. 环境配置

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据获取示例

```python
from src.data.fetcher import StockDataFetcher

# 初始化数据获取器
fetcher = StockDataFetcher(source='akshare')

# 获取股票数据
df = fetcher.get_daily_data(symbol='000001', start_date='2020-01-01', end_date='2023-12-31')
print(df.head())
```

### 3. 策略回测示例

```python
from src.backtest.engine import BacktestEngine
from src.strategy.moving_average import MovingAverageCrossStrategy

# 初始化策略
strategy = MovingAverageCrossStrategy(
    short_window=10,
    long_window=30
)

# 初始化回测引擎
engine = BacktestEngine(
    strategy=strategy,
    initial_cash=100000,
    commission=0.0003
)

# 运行回测
results = engine.run(data=df)
print(results.summary())
```

### 4. 机器学习策略示例

```python
from src.strategy.ml_strategies import RandomForestStrategy, FeatureEngineer

# 特征工程演示
features, target = FeatureEngineer.create_all_features(df, target_horizon=3)
print(f"生成特征数: {len(features.columns)}")

# 创建随机森林策略
ml_strategy = RandomForestStrategy(
    n_estimators=100,
    max_depth=10,
    lookback_days=200,
    prediction_horizon=3
)

# 训练机器学习模型
ml_strategy.train(df)
print(f"模型训练准确率: {ml_strategy.is_trained}")

# 生成交易信号
signals = ml_strategy.generate_signals(df)
print(f"信号分布: {signals['signal'].value_counts().to_dict()}")

# 回测机器学习策略
results = ml_strategy.backtest(df, initial_cash=100000)
print(f"总收益: {results['total_return']:.2%}")
print(f"夏普比率: {results['sharpe_ratio']:.2f}")
```

### 5. 机器学习增强的股票推荐

```python
from src.recommendation.stock_screener import StockScreener

# 创建股票筛选器（启用机器学习增强）
screener = StockScreener(data_source='akshare', enable_cache=True)

# 综合筛选（使用机器学习）
results = screener.comprehensive_screening(
    market='A',
    top_n=10,
    use_fundamentals=False,
    use_machine_learning=True  # 启用机器学习预测
)

print(f"推荐股票 ({len(results)} 只):")
for _, row in results.iterrows():
    ml_score = row.get('ml_score', 'N/A')
    print(f"{row['symbol']}: 综合得分={row['combined_score']:.1f}, ML得分={ml_score}")
```

### 6. 风险管理示例

```python
from src.risk.portfolio import PortfolioOptimizer

# 初始化投资组合优化器
optimizer = PortfolioOptimizer()

# 计算最优权重
weights = optimizer.optimize_weights(returns_df, method='max_sharpe')
print(weights)
```

## 配置说明

系统配置位于 `config/` 目录：

- `config/settings.yaml`: 主要配置（数据源、回测参数等）
- `config/strategies.yaml`: 策略配置
- `.env`: 环境变量（API密钥等）

## 依赖库

主要依赖：
- pandas, numpy: 数据处理
- akshare, yfinance: 数据获取
- backtrader: 回测引擎
- pyportfolioopt: 投资组合优化
- matplotlib, seaborn: 可视化
- scikit-learn: 机器学习算法（随机森林等）
- tensorflow (可选): 深度学习模型（LSTM等）
- schedule: 定时任务调度

## 贡献指南

1. Fork 本项目
2. 创建功能分支
3. 提交更改
4. 创建 Pull Request

## 机器学习策略功能

系统新增了强大的机器学习策略模块，提供以下功能：

### 1. 特征工程 (`FeatureEngineer`)
- 自动化提取价格、成交量、技术指标特征
- 支持序列特征生成（用于LSTM等时序模型）
- 目标变量自动标注（未来N期收益率）

### 2. 随机森林策略 (`RandomForestStrategy`)
- 基于scikit-learn的随机森林分类器
- 自动特征重要性分析和特征选择
- 可配置预测周期和模型参数
- 集成到现有回测框架

### 3. LSTM策略 (`LSTMStrategy`) 
- 基于TensorFlow的LSTM时序预测模型
- 序列数据处理和标准化
- 可配置网络结构和训练参数
- 预测置信度阈值控制

### 4. 机器学习增强的股票筛选
- 与传统技术指标筛选结合
- 动态权重分配（技术指标+机器学习预测）
- 可配置的机器学习评分阈值
- 集成到每周推荐系统

### 5. 使用示例
```bash
# 运行机器学习策略测试
python test_ml_strategies.py

# 运行机器学习增强推荐示例
python ml_recommendation_example.py

# 运行完整的每周推荐（启用机器学习）
python weekly_recommendation_example.py --mode single --use-ml
```

### 6. 性能优化建议
1. **数据质量**: 确保足够的历史数据（建议至少200个交易日）
2. **特征选择**: 使用特征重要性分析优化特征集
3. **参数调优**: 通过交叉验证优化模型参数
4. **集成学习**: 考虑多个机器学习模型的集成预测
5. **实时更新**: 定期重新训练模型以适应市场变化

## 许可证

MIT License