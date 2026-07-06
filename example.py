#!/usr/bin/env python3
"""
股票量化交易分析系统 - 示例脚本

这是一个完整的示例，展示如何使用本系统进行股票量化分析。
包括数据获取、处理、策略开发、回测和风险管理。

使用方法：
1. 安装依赖: pip install -r requirements.txt
2. 运行示例: python example.py
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 设置标准输出编码，避免Windows控制台编码问题
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except:
        pass

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.fetcher import StockDataFetcher
from src.data.processor import DataProcessor
from src.data.storage import DataStorage
from src.strategy.base import MovingAverageCrossStrategy, RSIStrategy
from src.strategy.indicators import TechnicalIndicators
from src.backtest.engine import BacktestEngine
from src.risk.portfolio import PortfolioOptimizer
from src.utils.config_loader import ConfigLoader


def example_data_fetching():
    """示例1: 数据获取"""
    print("=" * 60)
    print("示例1: 数据获取")
    print("=" * 60)
    
    # 创建数据获取器
    fetcher = StockDataFetcher(source='akshare', enable_cache=True)
    
    # 获取单只股票数据
    print("获取股票数据 (000001 平安银行)...")
    try:
        df = fetcher.get_daily_data(
            symbol='000001',
            start_date='2023-01-01',
            end_date='2023-12-31',
            adjust='qfq'
        )
        print(f"数据形状: {df.shape}")
        print(f"日期范围: {df.index[0]} 到 {df.index[-1]}")
        print(f"列名: {list(df.columns)}")
        print("\n前5行数据:")
        print(df.head())
    except Exception as e:
        print(f"数据获取失败: {e}")
        print("使用模拟数据继续演示...")
        import pandas as pd
        import numpy as np
        dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
        np.random.seed(42)
        # 生成模拟股票数据
        price = 100 + np.cumsum(np.random.randn(len(dates)) * 0.5)
        df = pd.DataFrame({
            'open': price + np.random.randn(len(dates)) * 0.5,
            'high': price + np.abs(np.random.randn(len(dates)) * 0.8),
            'low': price - np.abs(np.random.randn(len(dates)) * 0.8),
            'close': price,
            'volume': np.random.randint(100000, 1000000, len(dates))
        }, index=dates)
        print(f"模拟数据形状: {df.shape}")
        print(f"日期范围: {df.index[0]} 到 {df.index[-1]}")
        print(f"列名: {list(df.columns)}")
        print("\n前5行数据:")
        print(df.head())
    
    return df


def example_data_processing(data):
    """示例2: 数据处理"""
    print("\n" + "=" * 60)
    print("示例2: 数据处理")
    print("=" * 60)
    
    # 创建数据处理器
    processor = DataProcessor()
    
    # 数据清洗和特征计算
    print("执行数据处理流水线...")
    processed_data = processor.process_pipeline(
        data,
        steps=['clean', 'returns', 'volume', 'price_features', 'technical']
    )
    
    print(f"处理后的数据形状: {processed_data.shape}")
    print(f"新增列数: {len(processed_data.columns) - len(data.columns)}")
    print("\n部分技术指标:")
    indicator_cols = ['close', 'ma5', 'ma20', 'rsi_14', 'macd', 'bb_upper', 'bb_lower']
    available_cols = [col for col in indicator_cols if col in processed_data.columns]
    print(processed_data[available_cols].tail())
    
    return processed_data


def example_technical_indicators(data):
    """示例3: 技术指标计算"""
    print("\n" + "=" * 60)
    print("示例3: 技术指标计算")
    print("=" * 60)
    
    # 创建技术指标计算器
    indicators = TechnicalIndicators()
    
    # 计算单个指标
    print("计算移动平均线...")
    ma20 = indicators.moving_average(data, 'close', 20, 'sma')
    print(f"MA20 (最后5个值):\n{ma20.tail()}")
    
    # 计算RSI
    print("\n计算RSI...")
    rsi14 = indicators.rsi(data, 'close', 14)
    print(f"RSI14 (最后5个值):\n{rsi14.tail()}")
    
    # 计算所有指标
    print("\n计算所有技术指标...")
    df_with_indicators = indicators.calculate_all_indicators(data)
    print(f"新增指标列: {[col for col in df_with_indicators.columns if col not in data.columns]}")
    
    return df_with_indicators


def example_strategy_development(data):
    """示例4: 策略开发"""
    print("\n" + "=" * 60)
    print("示例4: 策略开发")
    print("=" * 60)
    
    # 创建移动平均线交叉策略
    print("创建移动平均线交叉策略...")
    ma_strategy = MovingAverageCrossStrategy(short_window=10, long_window=30)
    
    # 生成交易信号
    signals = ma_strategy.generate_signals(data)
    print(f"信号数据形状: {signals.shape}")
    print("\n信号分布:")
    print(signals['signal'].value_counts())
    
    # 计算策略收益
    results = ma_strategy.calculate_returns(data, signals)
    if not results.empty:
        print(f"\n策略累计收益: {results['strategy_cum_return'].iloc[-1]:.2%}")
        print(f"买入持有收益: {results['buy_hold_cum_return'].iloc[-1]:.2%}")
    
    # 创建RSI策略
    print("\n创建RSI策略...")
    rsi_strategy = RSIStrategy(rsi_period=14, oversold=30, overbought=70)
    rsi_signals = rsi_strategy.generate_signals(data)
    print(f"RSI信号分布:")
    print(rsi_signals['signal'].value_counts())
    
    return ma_strategy, rsi_strategy


def example_backtesting(data, strategy):
    """示例5: 策略回测"""
    print("\n" + "=" * 60)
    print("示例5: 策略回测")
    print("=" * 60)
    
    # 创建回测引擎
    engine = BacktestEngine(
        initial_cash=100000,
        commission=0.0003,
        slippage=0.0001
    )
    
    # 添加数据和策略
    engine.add_data('000001', data)
    engine.add_strategy('000001', strategy)
    
    # 运行回测
    print("运行回测...")
    results = engine.run(start_date='2023-01-15', end_date='2023-12-15')
    
    if results:
        # 生成绩效报告
        report = engine.get_performance_report(results)
        try:
            print(report)
        except UnicodeEncodeError:
            # 如果报告包含无法打印的字符，打印简化版本
            print("回测报告（简化版）:")
            print(f"总收益率: {results['total_return']:.2%}")
            print(f"年化收益率: {results['annual_return']:.2%}")
            print(f"夏普比率: {results['sharpe_ratio']:.2f}")
            print(f"最大回撤: {results['max_drawdown']:.2%}")
            print(f"总交易次数: {results['total_trades']}")
        
        # 显示关键指标
        print("关键指标:")
        print(f"总收益率: {results['total_return']:.2%}")
        print(f"年化收益率: {results['annual_return']:.2%}")
        print(f"夏普比率: {results['sharpe_ratio']:.2f}")
        print(f"最大回撤: {results['max_drawdown']:.2%}")
        print(f"总交易次数: {results['total_trades']}")
        
        # 绘制图表
        try:
            engine.plot_results(results)
            print("图表已显示")
        except:
            print("绘图功能需要matplotlib库")
    
    return results


def example_portfolio_optimization():
    """示例6: 投资组合优化"""
    print("\n" + "=" * 60)
    print("示例6: 投资组合优化")
    print("=" * 60)
    
    # 创建示例数据（3只资产的收益率）
    dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
    np.random.seed(42)
    
    returns_data = pd.DataFrame({
        '股票A': np.random.normal(0.0005, 0.02, len(dates)),
        '股票B': np.random.normal(0.0003, 0.015, len(dates)),
        '股票C': np.random.normal(0.0007, 0.025, len(dates))
    }, index=dates)
    
    print(f"收益率数据形状: {returns_data.shape}")
    
    # 创建投资组合优化器
    optimizer = PortfolioOptimizer(risk_free_rate=0.03)
    
    # 计算等权重组合指标
    equal_metrics = optimizer.calculate_portfolio_metrics(returns_data)
    print(f"\n等权重组合:")
    print(f"年化收益: {equal_metrics['annual_return']:.2%}")
    print(f"年化波动: {equal_metrics['annual_volatility']:.2%}")
    print(f"夏普比率: {equal_metrics['sharpe_ratio']:.2f}")
    
    # 最大化夏普比率优化
    print("\n最大化夏普比率优化...")
    sharpe_weights, sharpe_metrics = optimizer.optimize_max_sharpe(returns_data)
    print(f"最优权重: {sharpe_weights}")
    print(f"年化收益: {sharpe_metrics['annual_return']:.2%}")
    print(f"夏普比率: {sharpe_metrics['sharpe_ratio']:.2f}")
    
    # 最小化方差优化
    print("\n最小化方差优化...")
    minvar_weights, minvar_metrics = optimizer.optimize_min_variance(returns_data)
    print(f"最优权重: {minvar_weights}")
    print(f"年化波动: {minvar_metrics['annual_volatility']:.2%}")
    
    return optimizer, returns_data


def example_config_loader():
    """示例7: 配置管理"""
    print("\n" + "=" * 60)
    print("示例7: 配置管理")
    print("=" * 60)
    
    # 创建配置加载器
    config = ConfigLoader()
    
    # 获取配置
    default_source = config.get_setting('data.default_source', 'akshare')
    initial_cash = config.get_setting('backtest.initial_cash', 100000)
    
    print(f"默认数据源: {default_source}")
    print(f"初始资金: {initial_cash}")
    
    # 获取策略配置
    ma_config = config.get_strategy_config('moving_average_cross')
    print(f"移动平均线策略配置: {ma_config}")
    
    # 验证配置
    validation = config.validate_config()
    print(f"\n配置验证: {'通过' if validation['valid'] else '失败'}")
    
    if validation['warnings']:
        print("警告:")
        for warning in validation['warnings']:
            print(f"  - {warning}")
    
    return config


def example_complete_workflow():
    """示例8: 完整工作流程"""
    print("\n" + "=" * 60)
    print("示例8: 完整工作流程")
    print("=" * 60)
    
    print("1. 配置系统...")
    config = ConfigLoader()
    
    print("2. 获取数据...")
    fetcher = StockDataFetcher(
        source=config.get_setting('data.default_source', 'akshare'),
        enable_cache=config.get_setting('data.cache_enabled', True)
    )
    
    # 获取多只股票数据
    symbols = ['000001', '000002', '000003']
    data_dict = {}
    
    for symbol in symbols:
        print(f"  获取 {symbol} 数据...")
        df = fetcher.get_daily_data(
            symbol=symbol,
            start_date='2023-01-01',
            end_date='2023-06-30',
            adjust='qfq'
        )
        if not df.empty:
            data_dict[symbol] = df
    
    print(f"成功获取 {len(data_dict)} 只股票数据")
    
    if not data_dict:
        print("没有获取到数据，跳过后续步骤")
        return
    
    print("3. 数据处理...")
    processor = DataProcessor()
    processed_data = {}
    
    for symbol, df in data_dict.items():
        processed_data[symbol] = processor.process_pipeline(
            df,
            steps=['clean', 'returns', 'price_features']
        )
    
    print("4. 策略开发...")
    strategies = {}
    for symbol in processed_data.keys():
        strategies[symbol] = MovingAverageCrossStrategy(short_window=5, long_window=20)
    
    print("5. 回测分析...")
    engine = BacktestEngine(
        initial_cash=config.get_setting('backtest.initial_cash', 100000),
        commission=config.get_setting('backtest.commission', 0.0003),
        slippage=config.get_setting('backtest.slippage', 0.0001)
    )
    
    for symbol, df in processed_data.items():
        engine.add_data(symbol, df)
        engine.add_strategy(symbol, strategies[symbol])
    
    results = engine.run()
    
    if results:
        print(f"回测完成，总收益率: {results['total_return']:.2%}")
        print(f"夏普比率: {results['sharpe_ratio']:.2f}")
    
    print("6. 风险管理...")
    # 提取收益率数据用于投资组合优化
    returns_list = []
    for symbol, df in processed_data.items():
        if 'daily_return' in df.columns:
            returns_list.append(df['daily_return'])
    
    if returns_list:
        returns_df = pd.concat(returns_list, axis=1)
        returns_df.columns = list(processed_data.keys())[:len(returns_list)]
        
        optimizer = PortfolioOptimizer()
        sharpe_weights, sharpe_metrics = optimizer.optimize_max_sharpe(returns_df)
        
        print(f"最优投资组合权重: {sharpe_weights}")
        print(f"最优组合夏普比率: {sharpe_metrics['sharpe_ratio']:.2f}")
    
    print("\n完整工作流程演示完成!")


def main():
    """主函数"""
    print("股票量化交易分析系统 - 示例脚本")
    print("=" * 60)
    
    try:
        # 示例1: 数据获取
        data = example_data_fetching()
        
        # 示例2: 数据处理
        processed_data = example_data_processing(data)
        
        # 示例3: 技术指标计算
        df_with_indicators = example_technical_indicators(data)
        
        # 示例4: 策略开发
        ma_strategy, rsi_strategy = example_strategy_development(processed_data)
        
        # 示例5: 策略回测
        backtest_results = example_backtesting(processed_data, ma_strategy)
        
        # 示例6: 投资组合优化
        optimizer, returns_data = example_portfolio_optimization()
        
        # 示例7: 配置管理
        config = example_config_loader()
        
        # 示例8: 完整工作流程（跳过，避免网络请求）
        # example_complete_workflow()
        print("\n跳过完整工作流程示例（避免网络请求）")
        
        print("\n" + "=" * 60)
        print("所有示例执行完成!")
        print("=" * 60)
        
    except Exception as e:
        print(f"执行示例时出错: {e}")
        import traceback
        traceback.print_exc()
        
        print("\n注意: 某些示例可能需要网络连接或特定的API密钥")
        print("如果数据获取失败，可以修改示例代码使用本地数据或模拟数据")


if __name__ == '__main__':
    main()