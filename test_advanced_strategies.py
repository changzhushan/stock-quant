#!/usr/bin/env python3
"""
测试高级策略
"""

import sys
import os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.strategy import (
    MeanReversionStrategy,
    MomentumStrategy,
    BollingerBandsStrategy,
    TurtleTradingStrategy,
    create_strategy
)

def generate_test_data(n_days=200):
    """生成测试数据"""
    dates = pd.date_range('2023-01-01', periods=n_days, freq='D')
    np.random.seed(42)
    price = 100 + np.cumsum(np.random.randn(n_days) * 0.5)
    df = pd.DataFrame({
        'open': price + np.random.randn(n_days) * 0.5,
        'high': price + np.abs(np.random.randn(n_days) * 0.8),
        'low': price - np.abs(np.random.randn(n_days) * 0.8),
        'close': price,
        'volume': np.random.randint(100000, 1000000, n_days)
    }, index=dates)
    return df

def test_mean_reversion():
    """测试均值回归策略"""
    print("测试均值回归策略...")
    data = generate_test_data()
    strategy = MeanReversionStrategy(ma_window=20, zscore_threshold=2.0)
    signals = strategy.generate_signals(data)
    print(f"  信号形状: {signals.shape}")
    print(f"  信号分布: {signals['signal'].value_counts().to_dict()}")
    return signals

def test_momentum():
    """测试动量策略"""
    print("测试动量策略...")
    data = generate_test_data()
    strategy = MomentumStrategy(short_window=10, long_window=30, momentum_threshold=0.02)
    signals = strategy.generate_signals(data)
    print(f"  信号形状: {signals.shape}")
    print(f"  信号分布: {signals['signal'].value_counts().to_dict()}")
    return signals

def test_bollinger_bands():
    """测试布林带策略"""
    print("测试布林带策略...")
    data = generate_test_data()
    strategy = BollingerBandsStrategy(bb_window=20, bb_std=2.0)
    signals = strategy.generate_signals(data)
    print(f"  信号形状: {signals.shape}")
    print(f"  信号分布: {signals['signal'].value_counts().to_dict()}")
    return signals

def test_turtle_trading():
    """测试海龟交易策略"""
    print("测试海龟交易策略...")
    data = generate_test_data()
    strategy = TurtleTradingStrategy(
        entry_window=20,
        exit_window=10,
        atr_window=14,
        atr_multiplier=2.0,
        position_size_pct=0.01
    )
    signals = strategy.generate_signals(data)
    print(f"  信号形状: {signals.shape}")
    print(f"  信号分布: {signals['signal'].value_counts().to_dict()}")
    return signals

def test_strategy_factory():
    """测试策略工厂"""
    print("测试策略工厂...")
    data = generate_test_data()
    
    strategies_to_test = [
        ('mean_reversion', {'ma_window': 20, 'zscore_threshold': 2.0}),
        ('momentum', {'short_window': 10, 'long_window': 30, 'momentum_threshold': 0.02}),
        ('bollinger_bands', {'bb_window': 20, 'bb_std': 2.0}),
        ('turtle_trading', {'entry_window': 20, 'exit_window': 10})
    ]
    
    for strategy_name, params in strategies_to_test:
        try:
            strategy = create_strategy(strategy_name, **params)
            signals = strategy.generate_signals(data)
            print(f"  {strategy_name}: 成功生成{len(signals)}个信号")
        except Exception as e:
            print(f"  {strategy_name}: 失败 - {e}")

def main():
    """主测试函数"""
    print("=" * 60)
    print("高级策略测试")
    print("=" * 60)
    
    # 测试各个策略
    signals_mr = test_mean_reversion()
    signals_mom = test_momentum()
    signals_bb = test_bollinger_bands()
    signals_tt = test_turtle_trading()
    
    # 测试策略工厂
    test_strategy_factory()
    
    # 策略回测示例
    print("\n策略回测示例...")
    from src.backtest.engine import BacktestEngine
    
    # 使用均值回归策略进行回测
    data = generate_test_data(500)
    strategy = MeanReversionStrategy(ma_window=20, zscore_threshold=2.0)
    
    engine = BacktestEngine(initial_cash=100000, commission=0.0003, slippage=0.0001)
    engine.add_data('TEST', data)
    engine.add_strategy('TEST', strategy)
    
    results = engine.run()
    if results:
        print(f"  总收益率: {results['total_return']:.2%}")
        print(f"  夏普比率: {results['sharpe_ratio']:.2f}")
        print(f"  最大回撤: {results['max_drawdown']:.2%}")
        print(f"  总交易次数: {results['total_trades']}")
    
    print("\n所有测试完成!")

if __name__ == '__main__':
    main()