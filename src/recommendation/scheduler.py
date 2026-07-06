#!/usr/bin/env python3
"""
推荐系统调度器

支持定时运行推荐系统，生成每周推荐报告
"""

import schedule
import time
from datetime import datetime, timedelta
from loguru import logger
import os
import sys
from typing import Optional

from .recommendation_generator import RecommendationGenerator


class RecommendationScheduler:
    """推荐系统调度器"""
    
    def __init__(self, 
                 generator: Optional[RecommendationGenerator] = None,
                 run_on_start: bool = True):
        """
        初始化调度器
        
        Parameters
        ----------
        generator : Optional[RecommendationGenerator]
            推荐生成器实例，如果为None则创建新的
        run_on_start : bool
            启动时是否立即运行一次
        """
        self.generator = generator or RecommendationGenerator()
        self.run_on_start = run_on_start
        
    def run_weekly_recommendation(self, 
                                 market: str = 'A',
                                 top_n: int = 10,
                                 use_fundamentals: bool = False):
        """
        运行每周推荐任务
        
        Parameters
        ----------
        market : str
            市场类型
        top_n : int
            推荐股票数量
        use_fundamentals : bool
            是否使用基本面数据
        """
        logger.info("开始执行每周推荐任务...")
        
        try:
            result = self.generator.generate_weekly_recommendation(
                market=market,
                top_n=top_n,
                use_fundamentals=use_fundamentals,
                generate_report=True
            )
            
            if result and result.get('recommended_stocks'):
                logger.info(f"每周推荐任务完成，共推荐{len(result['recommended_stocks'])}只股票")
            else:
                logger.warning("每周推荐任务完成，但未筛选出推荐股票")
                
        except Exception as e:
            logger.error(f"执行每周推荐任务失败: {e}")
    
    def schedule_weekly_task(self, 
                            day_of_week: str = 'monday',
                            hour: int = 9,
                            minute: int = 0,
                            market: str = 'A',
                            top_n: int = 10,
                            use_fundamentals: bool = False):
        """
        安排每周任务
        
        Parameters
        ----------
        day_of_week : str
            星期几，可选 'monday', 'tuesday', ..., 'sunday'
        hour : int
            小时 (0-23)
        minute : int
            分钟 (0-59)
        market : str
            市场类型
        top_n : int
            推荐股票数量
        use_fundamentals : bool
            是否使用基本面数据
        """
        # 定义任务函数
        def task():
            self.run_weekly_recommendation(market=market, top_n=top_n, use_fundamentals=use_fundamentals)
        
        # 安排每周任务
        if day_of_week == 'monday':
            schedule.every().monday.at(f"{hour:02d}:{minute:02d}").do(task)
        elif day_of_week == 'tuesday':
            schedule.every().tuesday.at(f"{hour:02d}:{minute:02d}").do(task)
        elif day_of_week == 'wednesday':
            schedule.every().wednesday.at(f"{hour:02d}:{minute:02d}").do(task)
        elif day_of_week == 'thursday':
            schedule.every().thursday.at(f"{hour:02d}:{minute:02d}").do(task)
        elif day_of_week == 'friday':
            schedule.every().friday.at(f"{hour:02d}:{minute:02d}").do(task)
        elif day_of_week == 'saturday':
            schedule.every().saturday.at(f"{hour:02d}:{minute:02d}").do(task)
        elif day_of_week == 'sunday':
            schedule.every().sunday.at(f"{hour:02d}:{minute:02d}").do(task)
        else:
            raise ValueError(f"无效的星期几: {day_of_week}")
        
        logger.info(f"已安排每周{day_of_week} {hour:02d}:{minute:02d}执行推荐任务")
    
    def schedule_daily_task(self,
                           hour: int = 18,
                           minute: int = 0,
                           market: str = 'A',
                           top_n: int = 5,
                           use_fundamentals: bool = False):
        """
        安排每日任务（用于测试或每日监控）
        
        Parameters
        ----------
        hour : int
            小时 (0-23)
        minute : int
            分钟 (0-59)
        market : str
            市场类型
        top_n : int
            推荐股票数量
        use_fundamentals : bool
            是否使用基本面数据
        """
        # 定义任务函数
        def task():
            logger.info("开始执行每日推荐监控任务...")
            try:
                result = self.generator.generate_weekly_recommendation(
                    market=market,
                    top_n=top_n,
                    use_fundamentals=use_fundamentals,
                    generate_report=True
                )
                
                if result and result.get('recommended_stocks'):
                    logger.info(f"每日监控完成，当前推荐{len(result['recommended_stocks'])}只股票")
                    
            except Exception as e:
                logger.error(f"执行每日监控任务失败: {e}")
        
        # 安排每日任务
        schedule.every().day.at(f"{hour:02d}:{minute:02d}").do(task)
        logger.info(f"已安排每日{hour:02d}:{minute:02d}执行监控任务")
    
    def run_once(self, 
                market: str = 'A',
                top_n: int = 10,
                use_fundamentals: bool = False):
        """
        立即运行一次
        
        Parameters
        ----------
        market : str
            市场类型
        top_n : int
            推荐股票数量
        use_fundamentals : bool
            是否使用基本面数据
        """
        logger.info("立即运行推荐任务...")
        self.run_weekly_recommendation(market=market, top_n=top_n, use_fundamentals=use_fundamentals)
    
    def start_scheduler(self, check_interval: int = 60):
        """
        启动调度器
        
        Parameters
        ----------
        check_interval : int
            检查间隔（秒）
        """
        logger.info("启动推荐系统调度器...")
        
        # 启动时运行一次（如果配置）
        if self.run_on_start:
            self.run_once()
        
        logger.info("调度器已启动，按Ctrl+C停止")
        
        try:
            while True:
                schedule.run_pending()
                time.sleep(check_interval)
        except KeyboardInterrupt:
            logger.info("调度器已停止")
        except Exception as e:
            logger.error(f"调度器运行错误: {e}")


def main():
    """调度器命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='股票推荐系统调度器')
    parser.add_argument('--mode', choices=['once', 'schedule'], default='once',
                       help='运行模式: once(立即运行一次), schedule(启动调度器)')
    parser.add_argument('--market', default='A', help='市场类型')
    parser.add_argument('--top-n', type=int, default=10, help='推荐股票数量')
    parser.add_argument('--use-fundamentals', action='store_true', 
                       help='使用基本面数据（需要网络连接）')
    parser.add_argument('--day', default='monday', 
                       choices=['monday', 'tuesday', 'wednesday', 'thursday', 
                               'friday', 'saturday', 'sunday'],
                       help='每周任务执行日期（仅在schedule模式有效）')
    parser.add_argument('--hour', type=int, default=9, help='执行时间-小时')
    parser.add_argument('--minute', type=int, default=0, help='执行时间-分钟')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("股票推荐系统调度器")
    print("=" * 60)
    
    # 创建调度器
    scheduler = RecommendationScheduler(run_on_start=False)
    
    if args.mode == 'once':
        # 立即运行一次
        print(f"立即运行推荐任务...")
        print(f"市场: {args.market}, 推荐数量: {args.top_n}")
        scheduler.run_once(
            market=args.market,
            top_n=args.top_n,
            use_fundamentals=args.use_fundamentals
        )
        
    elif args.mode == 'schedule':
        # 安排定期任务
        print(f"安排每周{args.day} {args.hour:02d}:{args.minute:02d}执行推荐任务")
        print(f"市场: {args.market}, 推荐数量: {args.top_n}")
        
        scheduler.schedule_weekly_task(
            day_of_week=args.day,
            hour=args.hour,
            minute=args.minute,
            market=args.market,
            top_n=args.top_n,
            use_fundamentals=args.use_fundamentals
        )
        
        # 启动调度器
        scheduler.start_scheduler()
    
    print("程序结束")


if __name__ == '__main__':
    # 注意：需要安装schedule库: pip install schedule
    main()