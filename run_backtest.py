#!/usr/bin/env python3
"""
快速回测脚本 - 一键运行完整回测流程

用法:
    python run_backtest.py                    # 默认回测 000001
    python run_backtest.py 000001,000002      # 多股票
    python run_backtest.py --days 365         # 自定义天数
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from src.data.fetcher import StockDataFetcher
from src.data.processor import DataProcessor
from src.strategy.base import MovingAverageCrossStrategy
from src.strategy.indicators import TechnicalIndicators
from src.backtest.engine import BacktestEngine
from src.risk.portfolio import PortfolioOptimizer
from src.utils.config_loader import ConfigLoader


def run_backtest(symbols: list = None, days: int = 365):
    """执行回测"""
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    
    config = ConfigLoader()
    fetcher = StockDataFetcher(source='akshare', enable_cache=True)
    processor = DataProcessor()
    
    symbols = symbols or ['000001']
    print(f"\n{'='*60}")
    print(f"📈 股票量化回测系统")
    print(f"{'='*60}")
    print(f"标的: {', '.join(symbols)}")
    print(f"区间: {start_date} ~ {end_date} ({days}天)")
    print()
    
    # 1. 获取数据
    print("1️⃣  获取数据...")
    data_dict = {}
    for sym in symbols:
        df = fetcher.get_daily_data(sym.strip(), start_date, end_date)
        if not df.empty:
            data_dict[sym.strip()] = df
            print(f"   ✅ {sym.strip()}: {len(df)} 条")
        else:
            print(f"   ⚠️  {sym.strip()}: 无数据，跳过")
    
    if not data_dict:
        print("\n❌ 没有获取到任何数据，退出")
        return
    
    # 2. 数据处理
    print("\n2️⃣  数据处理...")
    processed = {}
    for sym, df in data_dict.items():
        proc = processor.process_pipeline(df, steps=['technical'])
        processed[sym] = proc
        print(f"   ✅ {sym}: {len(proc.columns)} 列")
    
    # 3. 运行回测
    print("\n3️⃣  运行回测...")
    engine = BacktestEngine(initial_cash=100000)
    
    for sym in processed:
        strategy = MovingAverageCrossStrategy(short_window=10, long_window=30)
        engine.add_data(sym, processed[sym])
        engine.add_strategy(sym, strategy)
    
    results = engine.run()
    
    if not results:
        print("\n❌ 回测未产生结果")
        return
    
    # 4. 输出报告
    print("\n4️⃣  回测报告")
    print("-" * 60)
    print(engine.get_performance_report(results))
    
    # 5. 组合优化（多股票时）
    if len(processed) > 1:
        print("\n5️⃣  组合优化...")
        returns_list = []
        for sym, df in processed.items():
            if 'daily_return' in df.columns:
                returns_list.append(df['daily_return'])
        
        if returns_list:
            ret_df = pd.concat(returns_list, axis=1)
            ret_df.columns = list(processed.keys())
            
            optimizer = PortfolioOptimizer()
            weights, metrics = optimizer.optimize_max_sharpe(ret_df)
            print(f"   最优夏普比率: {metrics['sharpe_ratio']:.2f}")
            print(f"   最优权重: {dict(zip(ret_df.columns, np.round(weights, 3)))}")
    
    print(f"\n{'='*60}")
    print("✅ 回测完成")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    # 解析参数
    args = sys.argv[1:]
    symbols = None
    days = 365
    
    i = 0
    while i < len(args):
        if args[i] == '--symbols' or args[i] == '-s':
            symbols = args[i+1].split(',')
            i += 2
        elif args[i] == '--days' or args[i] == '-d':
            days = int(args[i+1])
            i += 2
        else:
            # 直接传股票代码
            symbols = args[i].split(',')
            i += 1
    
    run_backtest(symbols, days)
