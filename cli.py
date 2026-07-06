#!/usr/bin/env python3
"""
股票量化交易系统 - 统一入口

用法:
    python cli.py backtest        # 运行回测
    python cli.py fetch           # 获取数据
    python cli.py screen          # 选股
    python cli.py optimize        # 组合优化
    python cli.py demo            # 运行完整示例
    python cli.py config          # 生成配置模板
"""

import argparse
import sys
import os
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from src.data.fetcher import StockDataFetcher
from src.data.processor import DataProcessor
from src.strategy.base import MovingAverageCrossStrategy, RSIStrategy
from src.backtest.engine import BacktestEngine
from src.risk.portfolio import PortfolioOptimizer
from src.utils.config_loader import ConfigLoader
from src.recommendation.stock_screener import StockScreener
from src.recommendation.recommendation_generator import RecommendationGenerator


def cmd_backtest(args):
    """运行回测"""
    config = ConfigLoader()
    fetcher = StockDataFetcher(
        source=config.get_setting('data.default_source', 'akshare'),
        enable_cache=True
    )
    
    symbols = args.symbols.split(',') if args.symbols else ['000001']
    data_dict = {}
    
    for sym in symbols:
        print(f"获取数据: {sym.strip()}...")
        df = fetcher.get_daily_data(
            symbol=sym.strip(),
            start_date=args.start,
            end_date=args.end,
            adjust='qfq'
        )
        if not df.empty:
            data_dict[sym.strip()] = df
    
    if not data_dict:
        print("没有获取到数据，使用模拟数据...")
        import pandas as pd
        import numpy as np
        dates = pd.date_range(args.start, args.end)
        np.random.seed(42)
        price = 100 + np.cumsum(np.random.randn(len(dates)) * 0.5)
        data_dict['000001'] = pd.DataFrame({
            'open': price + np.random.randn(len(dates)) * 0.3,
            'high': price + np.abs(np.random.randn(len(dates)) * 0.5),
            'low': price - np.abs(np.random.randn(len(dates)) * 0.5),
            'close': price,
            'volume': np.random.randint(100000, 1000000, len(dates))
        }, index=dates)
        data_dict['000001'].index.name = 'date'
    
    engine = BacktestEngine(
        initial_cash=args.cash,
        commission=config.get_setting('backtest.commission', 0.0003),
        slippage=config.get_setting('backtest.slippage', 0.0001)
    )
    
    strategy = MovingAverageCrossStrategy(short_window=args.short, long_window=args.long)
    
    for sym, df in data_dict.items():
        engine.add_data(sym, df)
        engine.add_strategy(sym, strategy)
    
    results = engine.run()
    if results:
        print(engine.get_performance_report(results))
    else:
        print("回测未产生结果")


def cmd_fetch(args):
    """获取数据"""
    config = ConfigLoader()
    fetcher = StockDataFetcher(
        source=config.get_setting('data.default_source', 'akshare'),
        enable_cache=True
    )
    
    if args.list:
        df = fetcher.get_stock_list()
        print(f"共获取 {len(df)} 只股票")
        print(df.head(20))
    elif args.realtime:
        symbols = args.realtime.split(',')
        df = fetcher.get_realtime_quote(symbols)
        print(df)
    else:
        symbols = args.symbols.split(',') if args.symbols else ['000001']
        for sym in symbols:
            df = fetcher.get_daily_data(sym.strip(), args.start, args.end)
            if not df.empty:
                print(f"\n{sym.strip()}: {len(df)} 条数据")
                print(df.tail())


def cmd_screen(args):
    """选股"""
    screener = StockScreener()
    df = screener.screen_stocks(
        min_volume=args.min_volume,
        max_pe=args.max_pe,
        min_growth=args.min_growth
    )
    print(f"筛选出 {len(df)} 只股票:")
    print(df.head(20).to_string(index=False))


def cmd_optimize(args):
    """组合优化"""
    config = ConfigLoader()
    fetcher = StockDataFetcher(source='akshare', enable_cache=True)
    processor = DataProcessor()
    optimizer = PortfolioOptimizer()
    
    symbols = args.symbols.split(',') if args.symbols else ['000001', '000002', '000333']
    returns_data = {}
    
    for sym in symbols:
        df = fetcher.get_daily_data(sym.strip(), args.start, args.end)
        if not df.empty:
            processed = processor.process_pipeline(df, steps=['returns'])
            if 'daily_return' in processed.columns:
                returns_data[sym.strip()] = processed['daily_return']
    
    if returns_data:
        ret_df = pd.DataFrame(returns_data)
        print("等权重组合:")
        metrics = optimizer.calculate_portfolio_metrics(ret_df)
        print(f"  年化收益: {metrics['annual_return']:.2%}")
        print(f"  夏普比率: {metrics['sharpe_ratio']:.2f}")
        
        print("\n最大化夏普优化:")
        weights, opt_metrics = optimizer.optimize_max_sharpe(ret_df)
        print(f"  权重: {dict(zip(ret_df.columns, weights))}")
        print(f"  夏普比率: {opt_metrics['sharpe_ratio']:.2f}")
    else:
        print("没有足够的数据")


def cmd_demo(args):
    """运行完整示例"""
    print("=" * 60)
    print("股票量化交易系统 - 完整示例")
    print("=" * 60)
    
    config = ConfigLoader()
    print(f"\n配置验证: {config.validate_config()['valid']}")
    
    fetcher = StockDataFetcher(source='akshare', enable_cache=True)
    df = fetcher.get_daily_data('000001', '2023-01-01', '2023-12-31')
    print(f"\n获取数据: {len(df)} 条")
    
    if not df.empty:
        processor = DataProcessor()
        df_proc = processor.process_pipeline(df, steps=['technical'])
        print(f"处理后: {len(df_proc.columns)} 列")
        
        engine = BacktestEngine(initial_cash=100000)
        strategy = MovingAverageCrossStrategy(short_window=10, long_window=30)
        engine.add_data('000001', df_proc)
        engine.add_strategy('000001', strategy)
        results = engine.run()
        
        if results:
            print(f"\n回测结果:")
            print(f"  总收益: {results['total_return']:.2%}")
            print(f"  年化: {results['annual_return']:.2%}")
            print(f"  夏普: {results['sharpe_ratio']:.2f}")
            print(f"  最大回撤: {results['max_drawdown']:.2%}")


def cmd_config(args):
    """生成配置模板"""
    config = ConfigLoader()
    config.save_config_template(args.output)
    print(f"配置模板已保存到: {args.output}")


def main():
    parser = argparse.ArgumentParser(
        description='股票量化交易系统',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest='command', help='子命令')
    
    # backtest
    p_bt = subparsers.add_parser('backtest', help='运行回测')
    p_bt.add_argument('--symbols', '-s', help='股票代码，逗号分隔')
    p_bt.add_argument('--start', default='2023-01-01')
    p_bt.add_argument('--end', default='2023-12-31')
    p_bt.add_argument('--cash', type=float, default=100000)
    p_bt.add_argument('--short', type=int, default=10)
    p_bt.add_argument('--long', type=int, default=30)
    
    # fetch
    p_fetch = subparsers.add_parser('fetch', help='获取数据')
    p_fetch.add_argument('--symbols', help='股票代码')
    p_fetch.add_argument('--start', default='2023-01-01')
    p_fetch.add_argument('--end', default='2023-12-31')
    p_fetch.add_argument('--list', action='store_true', help='获取股票列表')
    p_fetch.add_argument('--realtime', help='实时行情，逗号分隔')
    
    # screen
    p_screen = subparsers.add_parser('screen', help='选股筛选')
    p_screen.add_argument('--min-volume', type=float, default=1e6)
    p_screen.add_argument('--max-pe', type=float, default=50)
    p_screen.add_argument('--min-growth', type=float, default=0.1)
    
    # optimize
    p_opt = subparsers.add_parser('optimize', help='组合优化')
    p_opt.add_argument('--symbols', help='股票代码')
    p_opt.add_argument('--start', default='2023-01-01')
    p_opt.add_argument('--end', default='2023-12-31')
    
    # demo
    subparsers.add_parser('demo', help='运行完整示例')
    
    # config
    p_config = subparsers.add_parser('config', help='生成配置模板')
    p_config.add_argument('--output', '-o', default='config_template')
    
    args = parser.parse_args()
    
    commands = {
        'backtest': cmd_backtest,
        'fetch': cmd_fetch,
        'screen': cmd_screen,
        'optimize': cmd_optimize,
        'demo': cmd_demo,
        'config': cmd_config,
    }
    
    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
