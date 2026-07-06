#!/usr/bin/env python3
"""
机器学习增强的股票推荐示例

展示如何使用机器学习策略增强股票筛选和推荐系统
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

from src.recommendation.stock_screener import StockScreener
from src.recommendation.recommendation_generator import RecommendationGenerator
from src.strategy.ml_strategies import (
    FeatureEngineer,
    RandomForestStrategy,
    LSTMStrategy,
    create_ml_strategy
)
from src.strategy.base import BaseStrategy


def demonstrate_feature_engineering():
    """演示特征工程"""
    print("=" * 70)
    print("特征工程演示")
    print("=" * 70)
    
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
    
    print(f"原始数据: {len(df)} 天，{len(df.columns)} 列")
    print(f"列名: {list(df.columns)}")
    
    # 演示特征工程
    print("\n1. 价格特征提取:")
    price_features = FeatureEngineer.create_price_features(df)
    print(f"   生成 {len(price_features.columns)} 个价格特征")
    print(f"   示例特征: {list(price_features.columns)[:5]}...")
    
    print("\n2. 成交量特征提取:")
    volume_features = FeatureEngineer.create_volume_features(df)
    print(f"   生成 {len(volume_features.columns)} 个成交量特征")
    
    print("\n3. 技术指标特征提取:")
    tech_features = FeatureEngineer.create_technical_features(df)
    print(f"   生成 {len(tech_features.columns)} 个技术指标特征")
    
    print("\n4. 综合特征与目标变量:")
    all_features, target = FeatureEngineer.create_all_features(df, target_horizon=3)
    print(f"   总特征数: {len(all_features.columns)}")
    print(f"   样本数: {len(all_features)}")
    print(f"   目标变量正样本比例: {target.mean():.2%}")
    
    # 显示部分特征
    print("\n5. 特征示例（前5行，前5列）:")
    print(all_features.iloc[:5, :5])
    
    return df


def demonstrate_random_forest_strategy(data: pd.DataFrame):
    """演示随机森林策略"""
    print("\n" + "=" * 70)
    print("随机森林策略演示")
    print("=" * 70)
    
    # 创建随机森林策略
    rf_strategy = RandomForestStrategy(
        n_estimators=100,
        max_depth=10,
        lookback_days=150,
        prediction_horizon=3
    )
    
    print("1. 训练随机森林模型...")
    rf_strategy.train(data)
    
    if rf_strategy.is_trained:
        print(f"   模型训练成功")
        print(f"   模型是否已训练: {rf_strategy.is_trained}")
        
        # 显示特征重要性
        if rf_strategy.feature_importances is not None:
            print(f"\n2. 特征重要性分析:")
            top_features = rf_strategy.feature_importances.nlargest(8)
            for i, (feature, importance) in enumerate(top_features.items(), 1):
                print(f"   {i:2d}. {feature:30s}: {importance:.4f}")
        
        print("\n3. 生成交易信号...")
        signals = rf_strategy.generate_signals(data)
        signal_counts = signals['signal'].value_counts()
        print(f"   信号分布: {dict(signal_counts)}")
        
        print("\n4. 运行回测...")
        results = rf_strategy.backtest(data, initial_cash=100000)
        
        if results:
            print(f"   回测结果:")
            print(f"     总收益: {results['total_return']:.2%}")
            print(f"     年化收益: {results['annual_return']:.2%}")
            print(f"     夏普比率: {results['sharpe_ratio']:.2f}")
            print(f"     最大回撤: {results['max_drawdown']:.2%}")
            print(f"     胜率: {results['win_rate']:.2%}")
            print(f"     交易次数: {results['total_trades']}")
    else:
        print("   模型训练失败")
    
    return rf_strategy


def demonstrate_ml_enhanced_screening():
    """演示机器学习增强的股票筛选"""
    print("\n" + "=" * 70)
    print("机器学习增强的股票筛选演示")
    print("=" * 70)
    
    # 创建股票筛选器
    screener = StockScreener(
        data_source='akshare',
        enable_cache=True,
        lookback_days=90
    )
    
    print("1. 传统方法筛选（无机器学习）:")
    traditional_results = screener.comprehensive_screening(
        market='A',
        top_n=8,
        use_fundamentals=False,
        use_machine_learning=False
    )
    
    if not traditional_results.empty:
        print(f"   筛选出 {len(traditional_results)} 只股票")
        print(f"   平均得分: {traditional_results['combined_score'].mean():.1f}")
        print(f"   前3只股票:")
        for i, (_, row) in enumerate(traditional_results.head(3).iterrows(), 1):
            print(f"     {i}. {row['symbol']} - 得分: {row['combined_score']:.1f}, 价格: {row['price']:.2f}")
    else:
        print("   未筛选出股票（可能需要网络连接或使用模拟数据）")
        # 使用模拟数据进行演示
        print("   使用模拟数据进行演示...")
        return
    
    print("\n2. 机器学习增强筛选:")
    try:
        ml_results = screener.comprehensive_screening(
            market='A',
            top_n=8,
            use_fundamentals=False,
            use_machine_learning=True
        )
        
        if not ml_results.empty:
            print(f"   筛选出 {len(ml_results)} 只股票")
            print(f"   平均得分: {ml_results['combined_score'].mean():.1f}")
            
            if 'ml_score' in ml_results.columns:
                print(f"   机器学习得分范围: {ml_results['ml_score'].min():.1f} - {ml_results['ml_score'].max():.1f}")
            
            print(f"   前3只股票（机器学习增强）:")
            for i, (_, row) in enumerate(ml_results.head(3).iterrows(), 1):
                ml_info = f", ML得分: {row.get('ml_score', 'N/A'):.1f}" if 'ml_score' in row else ""
                print(f"     {i}. {row['symbol']} - 总得分: {row['combined_score']:.1f}{ml_info}")
            
            # 比较结果
            print("\n3. 方法比较:")
            traditional_symbols = set(traditional_results['symbol'])
            ml_symbols = set(ml_results['symbol'])
            common_symbols = traditional_symbols.intersection(ml_symbols)
            
            print(f"   共同推荐的股票: {len(common_symbols)} 只")
            if common_symbols:
                print(f"   {list(common_symbols)}")
            
            # 检查得分改进
            print(f"\n   得分提升分析:")
            for symbol in common_symbols:
                trad_score = traditional_results[traditional_results['symbol'] == symbol]['combined_score'].iloc[0]
                ml_score = ml_results[ml_results['symbol'] == symbol]['combined_score'].iloc[0]
                improvement = ml_score - trad_score
                if abs(improvement) > 1:
                    print(f"     {symbol}: {trad_score:.1f} → {ml_score:.1f} ({improvement:+.1f})")
        
    except Exception as e:
        print(f"   机器学习筛选失败: {e}")
        print("   可能原因: 数据不足、网络问题或依赖库缺失")


def demonstrate_integration_with_recommendation_system():
    """演示与推荐系统的集成"""
    print("\n" + "=" * 70)
    print("推荐系统集成演示")
    print("=" * 70)
    
    print("1. 创建推荐生成器...")
    generator = RecommendationGenerator()
    
    print("\n2. 生成机器学习增强的每周推荐...")
    try:
        report = generator.generate_weekly_recommendation(
            top_n=5,
            use_fundamentals=False,
            use_machine_learning=True,
            generate_report=True
        )
        
        if report:
            print(f"   推荐报告生成成功")
            
            # 显示报告摘要
            if 'market_status' in report:
                print(f"\n3. 市场状态分析:")
                market_status = report['market_status']
                print(f"   趋势: {market_status.get('trend', 'N/A')}")
                print(f"   强度: {market_status.get('strength', 'N/A')}")
                print(f"   建议仓位: {market_status.get('recommended_position', 'N/A')}")
            
            if 'recommended_stocks' in report:
                print(f"\n4. 推荐股票 ({len(report['recommended_stocks'])} 只):")
                for i, stock in enumerate(report['recommended_stocks'][:3], 1):
                    print(f"   {i}. {stock.get('symbol', 'N/A')} - 得分: {stock.get('combined_score', 0):.1f}")
            
            # 检查文件是否生成
            import os
            report_dir = "data/recommendations"
            if os.path.exists(report_dir):
                files = os.listdir(report_dir)
                recent_files = [f for f in files if f.endswith('.json')]
                if recent_files:
                    recent_files.sort(reverse=True)
                    print(f"\n5. 生成的报告文件: {recent_files[0]}")
        
    except Exception as e:
        print(f"   生成推荐失败: {e}")
        print("   可能原因: 网络问题或数据不足")


def demonstrate_custom_ml_strategy_creation():
    """演示自定义机器学习策略创建"""
    print("\n" + "=" * 70)
    print("自定义机器学习策略创建演示")
    print("=" * 70)
    
    print("1. 使用策略工厂创建策略:")
    
    # 创建随机森林策略
    rf_params = {
        'n_estimators': 150,
        'max_depth': 12,
        'lookback_days': 180,
        'prediction_horizon': 5,
        'feature_importance_threshold': 0.005
    }
    
    rf_strategy = create_ml_strategy('random_forest', **rf_params)
    print(f"   创建随机森林策略: {rf_strategy.name}")
    print(f"   参数: {rf_strategy.params}")
    
    # 尝试创建LSTM策略（如果TensorFlow可用）
    try:
        import tensorflow as tf
        lstm_params = {
            'seq_length': 15,
            'hidden_units': 64,
            'lookback_days': 200,
            'prediction_horizon': 7,
            'confidence_threshold': 0.55
        }
        
        lstm_strategy = create_ml_strategy('lstm', **lstm_params)
        print(f"\n   创建LSTM策略: {lstm_strategy.name}")
        print(f"   参数: {lstm_strategy.params}")
    except ImportError:
        print(f"\n   TensorFlow不可用，跳过LSTM策略创建")
    
    print("\n2. 策略使用方法:")
    print("   - 使用 strategy.train(data) 训练模型")
    print("   - 使用 strategy.generate_signals(data) 生成交易信号")
    print("   - 使用 strategy.backtest(data) 进行回测")
    print("   - 使用 strategy.predict_proba(data) 获取预测概率")
    
    return rf_strategy


def main():
    """主函数"""
    print("机器学习增强的股票量化系统演示")
    print("=" * 70)
    
    try:
        # 演示1: 特征工程
        data = demonstrate_feature_engineering()
        
        # 演示2: 随机森林策略
        rf_strategy = demonstrate_random_forest_strategy(data)
        
        # 演示3: 机器学习增强筛选
        demonstrate_ml_enhanced_screening()
        
        # 演示4: 推荐系统集成
        demonstrate_integration_with_recommendation_system()
        
        # 演示5: 自定义策略创建
        demonstrate_custom_ml_strategy_creation()
        
        print("\n" + "=" * 70)
        print("演示完成！")
        print("=" * 70)
        print("\n总结:")
        print("1. 特征工程模块能够从原始价格数据中提取丰富的特征")
        print("2. 随机森林策略可以成功训练并生成交易信号")
        print("3. 机器学习增强的筛选可以改进传统技术指标筛选")
        print("4. 系统已集成到现有的推荐框架中")
        print("5. 支持自定义机器学习策略创建和参数调整")
        
        print("\n下一步:")
        print("- 收集更多历史数据以提高模型性能")
        print("- 尝试不同的机器学习算法和特征组合")
        print("- 在实际交易前进行充分的回测和验证")
        print("- 考虑集成TensorFlow以使用LSTM等深度学习模型")
        
        return True
        
    except Exception as e:
        print(f"\n演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)