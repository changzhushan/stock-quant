#!/usr/bin/env python3
"""
测试系统导入和基本功能
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 设置标准输出编码为UTF-8，避免Windows控制台编码问题
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

print("测试模块导入...")

# 测试导入各个模块
modules_to_test = [
    "src.data.fetcher",
    "src.data.processor", 
    "src.data.storage",
    "src.strategy.base",
    "src.strategy.indicators",
    "src.backtest.engine",
    "src.risk.portfolio",
    "src.execution.simulator",
    "src.utils.config_loader"
]

for module_name in modules_to_test:
    try:
        __import__(module_name)
        print(f"[OK] {module_name}")
    except Exception as e:
        print(f"[FAIL] {module_name}: {e}")

print("\n测试配置加载...")
try:
    from src.utils.config_loader import ConfigLoader
    config = ConfigLoader()
    print(f"✓ 配置加载成功")
    print(f"  默认数据源: {config.get_setting('data.default_source', '未设置')}")
except Exception as e:
    print(f"✗ 配置加载失败: {e}")

print("\n测试技术指标计算...")
try:
    import pandas as pd
    import numpy as np
    from src.strategy.indicators import TechnicalIndicators
    
    # 创建模拟数据
    dates = pd.date_range('2023-01-01', periods=100, freq='D')
    np.random.seed(42)
    data = pd.DataFrame({
        'open': np.random.normal(100, 5, 100),
        'high': np.random.normal(105, 5, 100),
        'low': np.random.normal(95, 5, 100),
        'close': np.random.normal(100, 5, 100),
        'volume': np.random.randint(1000, 10000, 100)
    }, index=dates)
    
    indicators = TechnicalIndicators()
    ma = indicators.moving_average(data, 'close', 20, 'sma')
    print(f"✓ 移动平均线计算成功，形状: {ma.shape}")
    
    rsi = indicators.rsi(data, 'close', 14)
    print(f"✓ RSI计算成功，形状: {rsi.shape}")
    
    all_indicators = indicators.calculate_all_indicators(data)
    print(f"✓ 所有指标计算成功，新增列数: {len(all_indicators.columns) - len(data.columns)}")
except Exception as e:
    print(f"✗ 技术指标测试失败: {e}")

print("\n测试数据处理...")
try:
    from src.data.processor import DataProcessor
    
    processor = DataProcessor()
    processed = processor.process_pipeline(data, steps=['clean', 'returns', 'volume'])
    print(f"✓ 数据处理成功，形状: {processed.shape}")
except Exception as e:
    print(f"✗ 数据处理测试失败: {e}")

print("\n测试策略基类...")
try:
    from src.strategy.base import BaseStrategy, MovingAverageCrossStrategy
    
    ma_strategy = MovingAverageCrossStrategy(short_window=5, long_window=20)
    signals = ma_strategy.generate_signals(data)
    print(f"✓ 移动平均线策略信号生成成功，形状: {signals.shape}")
except Exception as e:
    print(f"✗ 策略测试失败: {e}")

print("\n测试投资组合优化...")
try:
    from src.risk.portfolio import PortfolioOptimizer
    
    # 创建模拟收益率数据
    returns = pd.DataFrame({
        'Asset_A': np.random.normal(0.001, 0.02, 100),
        'Asset_B': np.random.normal(0.0005, 0.015, 100),
        'Asset_C': np.random.normal(0.002, 0.025, 100)
    })
    
    optimizer = PortfolioOptimizer()
    weights, metrics = optimizer.optimize_max_sharpe(returns)
    print(f"✓ 投资组合优化成功")
    print(f"  最优权重: {weights}")
    print(f"  夏普比率: {metrics['sharpe_ratio']:.4f}")
except Exception as e:
    print(f"✗ 投资组合优化测试失败: {e}")

print("\n所有测试完成!")