#!/usr/bin/env python3
"""
每周实时股票推荐系统 - 示例脚本

这个脚本展示了如何使用新增加的推荐系统功能，
每周自动筛选出值得关注的股票，并生成详细报告。

主要功能：
1. 股票筛选：基于技术指标、流动性、价格等多维度筛选
2. 评分系统：为每只股票打分，识别最有潜力的标的
3. 推荐报告：生成包含市场分析、个股推荐、风险提示的完整报告
4. 定期运行：支持每周自动运行，生成最新推荐

使用方法：
1. 立即运行一次: python weekly_recommendation_example.py
2. 启动调度器: python weekly_recommendation_example.py --schedule
"""

import sys
import os
import argparse
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.recommendation import StockScreener, RecommendationGenerator, RecommendationScheduler


def run_single_recommendation():
    """运行单次推荐"""
    print("=" * 60)
    print("每周股票推荐系统 - 单次运行")
    print("=" * 60)
    
    print("\n1. 初始化筛选器...")
    screener = StockScreener(data_source='akshare', enable_cache=True, lookback_days=60)
    
    print("2. 运行综合筛选...")
    # 由于网络限制，暂时不使用基本面数据
    results = screener.comprehensive_screening(
        market='A',
        top_n=10,
        use_fundamentals=False
    )
    
    if not results.empty:
        print(f"\n筛选出 {len(results)} 只推荐股票：")
        print("-" * 50)
        for i, (_, row) in enumerate(results.iterrows(), 1):
            print(f"{i:2d}. {row['symbol']}")
            print(f"    价格: {row.get('price', 0):.2f}元 | RSI: {row.get('rsi', 0):.1f} | "
                  f"动量: {row.get('momentum_20', 0):.2%}")
            print(f"    技术得分: {row.get('technical_score', 0):.1f}/100 | "
                  f"综合得分: {row.get('combined_score', 0):.1f}/100")
    else:
        print("未筛选出符合条件的股票")
        return
    
    print("\n3. 生成推荐报告...")
    generator = RecommendationGenerator()
    recommendation = generator.generate_weekly_recommendation(
        market='A',
        top_n=10,
        use_fundamentals=False,
        generate_report=True
    )
    
    if recommendation:
        print(f"\n报告生成完成！")
        print(f"生成时间: {recommendation['generation_date']}")
        print(f"周期: {recommendation['week']}")
        print(f"市场状态: {recommendation['market_status']['overall_trend']}")
        print(f"\n报告已保存至: data/recommendations/")
        
        # 显示摘要
        summary = recommendation['summary']
        print(f"\n报告摘要:")
        print(f"  {summary['overview']}")
        print(f"  市场展望: {summary['market_outlook']}")
        print(f"  关键要点:")
        for point in summary['key_points']:
            print(f"    • {point}")
    
    print("\n单次推荐运行完成！")


def run_scheduler():
    """启动调度器"""
    print("=" * 60)
    print("每周股票推荐系统 - 调度器模式")
    print("=" * 60)
    
    print("\n启动推荐系统调度器...")
    print("将安排每周一早上9:00自动运行推荐任务")
    print("按Ctrl+C停止调度器")
    print("\n" + "-" * 40)
    
    scheduler = RecommendationScheduler(run_on_start=True)
    
    # 安排每周一早上9:00运行
    scheduler.schedule_weekly_task(
        day_of_week='monday',
        hour=9,
        minute=0,
        market='A',
        top_n=10,
        use_fundamentals=False
    )
    
    # 启动调度器
    scheduler.start_scheduler()


def test_screener():
    """测试筛选器功能"""
    print("=" * 60)
    print("股票筛选器功能测试")
    print("=" * 60)
    
    screener = StockScreener(data_source='akshare', enable_cache=True, lookback_days=60)
    
    # 测试获取符合条件的股票
    print("\n1. 获取符合条件的股票列表...")
    eligible_stocks = screener.get_eligible_stocks(
        market='A',
        min_price=5.0,
        max_price=200.0,
        min_volume=1000000
    )
    
    print(f"初步筛选出 {len(eligible_stocks)} 只符合条件的股票")
    
    if eligible_stocks:
        # 测试技术指标筛选（只测试前5只，避免时间过长）
        test_stocks = eligible_stocks[:5]
        print(f"\n2. 对前{len(test_stocks)}只股票进行技术指标筛选...")
        
        technical_results = screener.screen_by_technical_indicators(
            test_stocks,
            min_rsi=30.0,
            max_rsi=70.0,
            min_momentum=0.0,
            require_uptrend=True
        )
        
        print(f"技术指标筛选通过 {len(technical_results)} 只股票")
        
        if technical_results:
            print("\n通过技术筛选的股票:")
            for symbol, data in list(technical_results.items())[:3]:  # 只显示前3只
                print(f"  {symbol}: 价格{data['price']:.2f}, RSI{data['rsi']:.1f}, "
                      f"得分{data['score']:.1f}")
    
    print("\n筛选器测试完成！")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='每周股票推荐系统示例')
    parser.add_argument('--mode', choices=['single', 'schedule', 'test'], 
                       default='single', help='运行模式')
    parser.add_argument('--top-n', type=int, default=10, help='推荐股票数量')
    
    args = parser.parse_args()
    
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        if args.mode == 'single':
            run_single_recommendation()
        elif args.mode == 'schedule':
            run_scheduler()
        elif args.mode == 'test':
            test_screener()
            
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"\n程序运行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()