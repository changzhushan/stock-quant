#!/usr/bin/env python3
"""
测试机器学习策略
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

from src.strategy.ml_strategies import (
    FeatureEngineer,
    RandomForestStrategy,
    LSTMStrategy,
    create_ml_strategy
)


def test_feature_engineering():
    """测试特征工程"""
    print("=" * 60)
    print("测试特征工程")
    print("=" * 60)
    
    # 创建示例数据
    dates = pd.date_range('2023-01-01', '2023-03-31', freq='D')
    np.random.seed(42)
    
    df = pd.DataFrame({
        'open': np.random.randn(len(dates)) * 10 + 100,
        'high': np.random.randn(len(dates)) * 10 + 105,
        'low': np.random.randn(len(dates)) * 10 + 95,
        'close': np.random.randn(len(dates)) * 10 + 102,
        'volume': np.random.randint(1000000, 10000000, len(dates))
    }, index=dates)
    
    print(f"原始数据形状: {df.shape}")
    
    # 测试价格特征
    price_features = FeatureEngineer.create_price_features(df)
    print(f"价格特征形状: {price_features.shape}")
    print(f"价格特征列数: {len(price_features.columns)}")
    print(f"前5个价格特征列: {list(price_features.columns)[:5]}")
    
    # 测试成交量特征
    volume_features = FeatureEngineer.create_volume_features(df)
    print(f"成交量特征形状: {volume_features.shape}")
    
    # 测试技术指标特征
    tech_features = FeatureEngineer.create_technical_features(df)
    print(f"技术指标特征形状: {tech_features.shape}")
    
    # 测试所有特征
    all_features, target = FeatureEngineer.create_all_features(df, target_horizon=3)
    print(f"所有特征形状: {all_features.shape}")
    print(f"目标变量形状: {target.shape}")
    print(f"正样本比例: {target.mean():.2%}")
    
    return True


def test_random_forest_strategy():
    """测试随机森林策略"""
    print("\n" + "=" * 60)
    print("测试随机森林策略")
    print("=" * 60)
    
    # 创建示例数据
    dates = pd.date_range('2023-01-01', '2023-06-30', freq='D')
    np.random.seed(42)
    
    df = pd.DataFrame({
        'open': np.random.randn(len(dates)) * 10 + 100,
        'high': np.random.randn(len(dates)) * 10 + 105,
        'low': np.random.randn(len(dates)) * 10 + 95,
        'close': np.random.randn(len(dates)) * 10 + 102,
        'volume': np.random.randint(1000000, 10000000, len(dates))
    }, index=dates)
    
    # 创建策略实例
    rf_strategy = RandomForestStrategy(
        n_estimators=50,  # 测试时使用较小的树
        max_depth=5,
        lookback_days=100,
        prediction_horizon=3
    )
    
    # 训练模型
    print("训练随机森林模型...")
    rf_strategy.train(df)
    
    if not rf_strategy.is_trained:
        print("模型训练失败")
        return False
    
    print("模型训练成功")
    print(f"模型是否已训练: {rf_strategy.is_trained}")
    
    # 生成信号
    print("\n生成交易信号...")
    signals = rf_strategy.generate_signals(df)
    
    if signals.empty:
        print("未生成信号")
        return False
    
    print(f"信号数据形状: {signals.shape}")
    print(f"信号分布: {signals['signal'].value_counts().to_dict()}")
    
    # 运行回测
    print("\n运行回测...")
    results = rf_strategy.backtest(df, initial_cash=100000)
    
    if results:
        print(f"回测结果:")
        print(f"  总收益: {results['total_return']:.2%}")
        print(f"  年化收益: {results['annual_return']:.2%}")
        print(f"  夏普比率: {results['sharpe_ratio']:.2f}")
        print(f"  最大回撤: {results['max_drawdown']:.2%}")
        print(f"  胜率: {results['win_rate']:.2%}")
        print(f"  交易次数: {results['total_trades']}")
        
        # 检查特征重要性
        if hasattr(rf_strategy, 'feature_importances') and rf_strategy.feature_importances is not None:
            print(f"\n特征重要性（前5个）:")
            top_features = rf_strategy.feature_importances.nlargest(5)
            for feature, importance in top_features.items():
                print(f"  {feature}: {importance:.4f}")
    
    return True


def test_lstm_strategy():
    """测试LSTM策略（如果TensorFlow可用）"""
    print("\n" + "=" * 60)
    print("测试LSTM策略")
    print("=" * 60)
    
    try:
        import tensorflow as tf
        print("TensorFlow可用，版本:", tf.__version__)
        
        # 创建示例数据
        dates = pd.date_range('2023-01-01', '2023-06-30', freq='D')
        np.random.seed(42)
        
        df = pd.DataFrame({
            'open': np.random.randn(len(dates)) * 10 + 100,
            'high': np.random.randn(len(dates)) * 10 + 105,
            'low': np.random.randn(len(dates)) * 10 + 95,
            'close': np.random.randn(len(dates)) * 10 + 102,
            'volume': np.random.randint(1000000, 10000000, len(dates))
        }, index=dates)
        
        # 创建策略实例
        lstm_strategy = LSTMStrategy(
            seq_length=10,
            hidden_units=20,  # 测试时使用较小的网络
            lookback_days=100,
            prediction_horizon=3,
            confidence_threshold=0.3  # 测试时降低阈值
        )
        
        # 训练模型
        print("训练LSTM模型...")
        lstm_strategy.train(df, epochs=10, batch_size=16)  # 测试时使用较少的epochs
        
        if not lstm_strategy.is_trained:
            print("LSTM模型训练失败")
            return False
        
        print("LSTM模型训练成功")
        
        # 生成信号
        print("\n生成LSTM交易信号...")
        signals = lstm_strategy.generate_signals(df)
        
        if signals.empty:
            print("未生成LSTM信号")
            return False
        
        print(f"LSTM信号数据形状: {signals.shape}")
        print(f"LSTM信号分布: {signals['signal'].value_counts().to_dict()}")
        
        # 运行回测
        print("\n运行LSTM回测...")
        results = lstm_strategy.backtest(df, initial_cash=100000)
        
        if results:
            print(f"LSTM回测结果:")
            print(f"  总收益: {results['total_return']:.2%}")
            print(f"  年化收益: {results['annual_return']:.2%}")
            print(f"  夏普比率: {results['sharpe_ratio']:.2f}")
            print(f"  最大回撤: {results['max_drawdown']:.2%}")
            print(f"  交易次数: {results['total_trades']}")
        
        return True
        
    except ImportError:
        print("TensorFlow不可用，跳过LSTM策略测试")
        return True  # 这不是失败，只是跳过
    except Exception as e:
        print(f"LSTM策略测试失败: {e}")
        return False


def test_strategy_factory():
    """测试策略工厂"""
    print("\n" + "=" * 60)
    print("测试策略工厂")
    print("=" * 60)
    
    # 测试创建随机森林策略
    try:
        rf_strategy = create_ml_strategy('random_forest', 
                                         n_estimators=30,
                                         max_depth=5)
        print("成功创建随机森林策略")
        print(f"策略名称: {rf_strategy.name}")
        print(f"策略参数: {rf_strategy.params}")
    except Exception as e:
        print(f"创建随机森林策略失败: {e}")
        return False
    
    # 测试创建LSTM策略
    try:
        lstm_strategy = create_ml_strategy('lstm',
                                          seq_length=10,
                                          hidden_units=20)
        print("\n成功创建LSTM策略")
        print(f"策略名称: {lstm_strategy.name}")
        print(f"策略参数: {lstm_strategy.params}")
    except Exception as e:
        print(f"\n创建LSTM策略失败（可能缺少TensorFlow）: {e}")
    
    # 测试无效策略名称
    try:
        invalid_strategy = create_ml_strategy('invalid_strategy')
        print("\n错误：应该抛出异常但未抛出")
        return False
    except ValueError as e:
        print(f"\n正确捕获无效策略名称错误: {e}")
    
    return True


def main():
    """主测试函数"""
    print("机器学习策略测试开始")
    print("=" * 60)
    
    tests = [
        ("特征工程", test_feature_engineering),
        ("随机森林策略", test_random_forest_strategy),
        ("LSTM策略", test_lstm_strategy),
        ("策略工厂", test_strategy_factory),
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            print(f"\n>>> 开始测试: {test_name}")
            success = test_func()
            results[test_name] = success
            status = "通过" if success else "失败"
            print(f"<<< {test_name}: {status}")
        except Exception as e:
            print(f"<<< {test_name}: 异常 - {e}")
            results[test_name] = False
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    total_tests = len(results)
    passed_tests = sum(results.values())
    
    for test_name, success in results.items():
        status = "通过" if success else "失败"
        print(f"{test_name}: {status}")
    
    print(f"\n总计: {passed_tests}/{total_tests} 项测试通过")
    
    if passed_tests == total_tests:
        print("\n所有测试通过！机器学习策略集成成功。")
        return True
    else:
        print(f"\n{total_tests - passed_tests} 项测试失败，请检查问题。")
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)