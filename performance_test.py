#!/usr/bin/env python3
"""
性能测试脚本
测试系统各个模块在不同数据规模下的性能表现
"""

import sys
import os
import time
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.processor import DataProcessor
from src.strategy.indicators import TechnicalIndicators
from src.strategy.base import MovingAverageCrossStrategy
from src.risk.portfolio import PortfolioOptimizer
from src.backtest.engine import BacktestEngine

def generate_test_data(n_days=100, n_assets=1):
    """生成测试数据"""
    dates = pd.date_range('2020-01-01', periods=n_days, freq='D')
    data_frames = {}
    
    for i in range(n_assets):
        np.random.seed(42 + i)
        price = 100 + np.cumsum(np.random.randn(n_days) * 0.5)
        df = pd.DataFrame({
            'open': price + np.random.randn(n_days) * 0.5,
            'high': price + np.abs(np.random.randn(n_days) * 0.8),
            'low': price - np.abs(np.random.randn(n_days) * 0.8),
            'close': price,
            'volume': np.random.randint(100000, 1000000, n_days)
        }, index=dates)
        data_frames[f'ASSET_{i}'] = df
    
    return data_frames

def test_data_processing(data_frames):
    """测试数据处理性能"""
    print("\n" + "=" * 60)
    print("数据处理性能测试")
    print("=" * 60)
    
    processor = DataProcessor()
    results = []
    
    for name, df in data_frames.items():
        start_time = time.time()
        processed = processor.process_pipeline(
            df, 
            steps=['clean', 'returns', 'volume', 'price_features', 'technical']
        )
        elapsed = time.time() - start_time
        results.append((name, df.shape[0], processed.shape[0], elapsed))
        print(f"{name}: {df.shape[0]}行 -> {processed.shape[0]}行, 耗时: {elapsed:.3f}秒")
    
    return results

def test_technical_indicators(data_frames):
    """测试技术指标计算性能"""
    print("\n" + "=" * 60)
    print("技术指标计算性能测试")
    print("=" * 60)
    
    indicators = TechnicalIndicators()
    results = []
    
    for name, df in data_frames.items():
        start_time = time.time()
        df_with_indicators = indicators.calculate_all_indicators(df)
        elapsed = time.time() - start_time
        original_cols = len(df.columns)
        new_cols = len(df_with_indicators.columns)
        results.append((name, df.shape[0], new_cols - original_cols, elapsed))
        print(f"{name}: {df.shape[0]}行, 新增{new_cols - original_cols}个指标, 耗时: {elapsed:.3f}秒")
    
    return results

def test_strategy_signal_generation(data_frames):
    """测试策略信号生成性能"""
    print("\n" + "=" * 60)
    print("策略信号生成性能测试")
    print("=" * 60)
    
    strategy = MovingAverageCrossStrategy(short_window=10, long_window=30)
    results = []
    
    for name, df in data_frames.items():
        start_time = time.time()
        signals = strategy.generate_signals(df)
        elapsed = time.time() - start_time
        results.append((name, df.shape[0], elapsed))
        print(f"{name}: {df.shape[0]}行, 信号生成耗时: {elapsed:.3f}秒")
    
    return results

def test_backtesting(data_frames):
    """测试回测性能"""
    print("\n" + "=" * 60)
    print("回测性能测试")
    print("=" * 60)
    
    engine = BacktestEngine(initial_cash=100000, commission=0.0003, slippage=0.0001)
    results = []
    
    # 只测试第一个资产，避免多资产回测时间过长
    name, df = next(iter(data_frames.items()))
    
    # 添加数据
    engine.add_data(name, df)
    engine.add_strategy(name, MovingAverageCrossStrategy(short_window=10, long_window=30))
    
    start_time = time.time()
    backtest_results = engine.run()
    elapsed = time.time() - start_time
    
    if backtest_results:
        results.append((name, df.shape[0], elapsed, backtest_results['total_return']))
        print(f"{name}: {df.shape[0]}行, 回测耗时: {elapsed:.3f}秒, 收益率: {backtest_results['total_return']:.2%}")
    
    return results

def test_portfolio_optimization(data_frames):
    """测试投资组合优化性能"""
    print("\n" + "=" * 60)
    print("投资组合优化性能测试")
    print("=" * 60)
    
    # 提取收益率数据
    returns_list = []
    for name, df in data_frames.items():
        if 'daily_return' in df.columns:
            returns_list.append(df['daily_return'])
        else:
            # 计算日收益率
            returns_list.append(df['close'].pct_change().dropna())
    
    if len(returns_list) < 2:
        print("需要至少2个资产进行投资组合优化")
        return []
    
    returns_df = pd.concat(returns_list, axis=1)
    returns_df.columns = list(data_frames.keys())[:len(returns_list)]
    
    optimizer = PortfolioOptimizer()
    results = []
    
    # 测试最大化夏普比率优化
    start_time = time.time()
    weights, metrics = optimizer.optimize_max_sharpe(returns_df)
    elapsed = time.time() - start_time
    
    results.append(('max_sharpe', returns_df.shape[0], returns_df.shape[1], elapsed))
    print(f"最大化夏普比率优化: {returns_df.shape[0]}天×{returns_df.shape[1]}资产, 耗时: {elapsed:.3f}秒")
    
    # 测试最小化方差优化
    start_time = time.time()
    weights, metrics = optimizer.optimize_min_variance(returns_df)
    elapsed = time.time() - start_time
    
    results.append(('min_variance', returns_df.shape[0], returns_df.shape[1], elapsed))
    print(f"最小化方差优化: {returns_df.shape[0]}天×{returns_df.shape[1]}资产, 耗时: {elapsed:.3f}秒")
    
    return results

def main():
    """主测试函数"""
    print("股票量化交易分析系统 - 性能测试")
    print("=" * 60)
    
    # 定义不同规模的数据集
    test_cases = [
        ('小型数据集', 100, 1),
        ('中型数据集', 1000, 3),
        ('大型数据集', 5000, 5)
    ]
    
    all_results = {}
    
    for case_name, n_days, n_assets in test_cases:
        print(f"\n{'='*60}")
        print(f"测试用例: {case_name} ({n_days}天, {n_assets}个资产)")
        print(f"{'='*60}")
        
        # 生成测试数据
        print(f"生成测试数据...")
        data_frames = generate_test_data(n_days, n_assets)
        
        # 运行各个性能测试
        processing_results = test_data_processing(data_frames)
        indicator_results = test_technical_indicators(data_frames)
        strategy_results = test_strategy_signal_generation(data_frames)
        
        # 回测只测试第一个资产
        single_asset = {k: v for k, v in list(data_frames.items())[:1]}
        backtest_results = test_backtesting(single_asset)
        
        # 投资组合优化需要至少2个资产
        if n_assets >= 2:
            portfolio_results = test_portfolio_optimization(data_frames)
            all_results[case_name] = {
                'processing': processing_results,
                'indicators': indicator_results,
                'strategy': strategy_results,
                'backtest': backtest_results,
                'portfolio': portfolio_results
            }
        else:
            all_results[case_name] = {
                'processing': processing_results,
                'indicators': indicator_results,
                'strategy': strategy_results,
                'backtest': backtest_results,
                'portfolio': []
            }
    
    # 输出性能总结
    print("\n" + "=" * 60)
    print("性能测试总结")
    print("=" * 60)
    
    for case_name, results in all_results.items():
        print(f"\n{case_name}:")
        
        if results['processing']:
            total_time = sum(r[3] for r in results['processing'])
            print(f"  数据处理: {total_time:.3f}秒")
        
        if results['indicators']:
            total_time = sum(r[3] for r in results['indicators'])
            print(f"  指标计算: {total_time:.3f}秒")
        
        if results['strategy']:
            total_time = sum(r[2] for r in results['strategy'])
            print(f"  策略信号: {total_time:.3f}秒")
        
        if results['backtest']:
            total_time = sum(r[2] for r in results['backtest'])
            print(f"  回测引擎: {total_time:.3f}秒")
        
        if results['portfolio']:
            total_time = sum(r[3] for r in results['portfolio'])
            print(f"  组合优化: {total_time:.3f}秒")
    
    print("\n性能测试完成!")

if __name__ == '__main__':
    main()