import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple, Union
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
from loguru import logger

from ..strategy.base import BaseStrategy


class BacktestEngine:
    """回测引擎"""

    def __init__(self, initial_cash: float = 100000.0, commission: float = 0.0003,
                 slippage: float = 0.0001, benchmark: Optional[str] = None):
        """
        初始化回测引擎

        Parameters
        ----------
        initial_cash : float
            初始资金
        commission : float
            佣金费率
        slippage : float
            滑点
        benchmark : Optional[str]
            基准指数代码
        """
        self.initial_cash = initial_cash
        self.commission = commission
        self.slippage = slippage
        self.benchmark = benchmark
        
        self.positions = {}  # 持仓 {symbol: shares}
        self.cash = initial_cash
        self.portfolio_value = initial_cash
        self.trade_log = []  # 交易日志
        self.daily_values = []  # 每日资产价值
        self.daily_dates = []  # 每日日期
        
        self.strategies = {}  # 策略 {symbol: strategy}
        self.data = {}  # 数据 {symbol: dataframe}
        
    def add_data(self, symbol: str, data: pd.DataFrame):
        """
        添加数据

        Parameters
        ----------
        symbol : str
            股票代码
        data : pd.DataFrame
            价格数据，必须包含'close'列
        """
        if 'close' not in data.columns:
            raise ValueError(f"数据必须包含'close'列: {symbol}")
        
        self.data[symbol] = data.copy()
        logger.info(f"添加数据: {symbol}, 数据形状: {data.shape}")
        
    def add_strategy(self, symbol: str, strategy: BaseStrategy):
        """
        添加策略

        Parameters
        ----------
        symbol : str
            股票代码
        strategy : BaseStrategy
            策略实例
        """
        if symbol not in self.data:
            logger.warning(f"尚未为{symbol}添加数据，请先添加数据")
            return
            
        self.strategies[symbol] = strategy
        logger.info(f"添加策略: {symbol} - {strategy.name}")
        
    def run(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Dict[str, Any]:
        """
        运行回测

        Parameters
        ----------
        start_date : Optional[str]
            开始日期
        end_date : Optional[str]
            结束日期

        Returns
        -------
        Dict[str, Any]
            回测结果
        """
        if not self.data:
            logger.error("没有可用的数据")
            return {}
            
        # 确定回测日期范围
        all_dates = []
        for symbol, df in self.data.items():
            all_dates.extend(df.index.tolist())
            
        if not all_dates:
            logger.error("没有有效的日期数据")
            return {}
            
        all_dates = sorted(list(set(all_dates)))
        
        if start_date:
            start_date = pd.to_datetime(start_date)
            all_dates = [d for d in all_dates if d >= start_date]
            
        if end_date:
            end_date = pd.to_datetime(end_date)
            all_dates = [d for d in all_dates if d <= end_date]
            
        if not all_dates:
            logger.error("在指定日期范围内没有数据")
            return {}
            
        logger.info(f"回测日期范围: {all_dates[0]} 到 {all_dates[-1]}, 共{len(all_dates)}个交易日")
        
        # 重置状态
        self._reset()
        
        # 为每个日期运行回测
        for i, date in enumerate(all_dates):
            self._run_day(date, i)
            
        # 计算回测结果
        results = self._calculate_results(all_dates)
        
        return results
        
    def _reset(self):
        """重置回测状态"""
        self.positions = {}
        self.cash = self.initial_cash
        self.portfolio_value = self.initial_cash
        self.trade_log = []
        self.daily_values = []
        self.daily_dates = []
        
    def _run_day(self, date: datetime, day_index: int):
        """
        运行单日回测

        Parameters
        ----------
        date : datetime
            当前日期
        day_index : int
            日期索引
        """
        # 获取当日所有股票的数据
        daily_data = {}
        for symbol, df in self.data.items():
            if date in df.index:
                daily_data[symbol] = df.loc[date]
                
        if not daily_data:
            return
            
        # 生成交易信号
        signals = {}
        for symbol, strategy in self.strategies.items():
            if symbol in daily_data:
                # 获取历史数据（到当前日期）
                hist_data = self.data[symbol].iloc[:day_index+1]
                signal_df = strategy.generate_signals(hist_data)
                if not signal_df.empty:
                    signals[symbol] = signal_df.iloc[-1]['signal']  # 最新信号
                    
        # 执行交易
        self._execute_trades(date, daily_data, signals)
        
        # 计算当日资产价值
        self._calculate_daily_value(date, daily_data)
        
    def _execute_trades(self, date: datetime, daily_data: Dict[str, pd.Series], 
                       signals: Dict[str, float]):
        """
        执行交易

        Parameters
        ----------
        date : datetime
            交易日期
        daily_data : Dict[str, pd.Series]
            当日数据
        signals : Dict[str, float]
            交易信号
        """
        for symbol, signal in signals.items():
            if symbol not in daily_data:
                continue
                
            current_price = daily_data[symbol]['close']
            current_position = self.positions.get(symbol, 0)
            
            # 买入信号
            if signal == 1 and current_position == 0:
                # 计算可买数量
                buy_price = current_price * (1 + self.slippage)
                max_shares = int(self.cash / (buy_price * (1 + self.commission)))
                
                if max_shares > 0:
                    cost = max_shares * buy_price * (1 + self.commission)
                    self.cash -= cost
                    self.positions[symbol] = max_shares
                    
                    self.trade_log.append({
                        'date': date,
                        'symbol': symbol,
                        'type': 'BUY',
                        'price': buy_price,
                        'shares': max_shares,
                        'value': cost,
                        'cash': self.cash,
                        'commission': cost - (max_shares * buy_price)
                    })
                    
            # 卖出信号
            elif signal == -1 and current_position > 0:
                sell_price = current_price * (1 - self.slippage)
                proceeds = current_position * sell_price * (1 - self.commission)
                self.cash += proceeds
                
                self.trade_log.append({
                    'date': date,
                    'symbol': symbol,
                    'type': 'SELL',
                    'price': sell_price,
                    'shares': current_position,
                    'value': proceeds,
                    'cash': self.cash,
                    'commission': (current_position * sell_price) - proceeds
                })
                
                self.positions[symbol] = 0
                
    def _calculate_daily_value(self, date: datetime, daily_data: Dict[str, pd.Series]):
        """
        计算每日资产价值

        Parameters
        ----------
        date : datetime
            日期
        daily_data : Dict[str, pd.Series]
            当日数据
        """
        position_value = 0
        for symbol, shares in self.positions.items():
            if symbol in daily_data:
                position_value += shares * daily_data[symbol]['close']
                
        total_value = self.cash + position_value
        
        self.daily_values.append(total_value)
        self.daily_dates.append(date)
        self.portfolio_value = total_value
        
    def _calculate_results(self, all_dates: List[datetime]) -> Dict[str, Any]:
        """
        计算回测结果

        Parameters
        ----------
        all_dates : List[datetime]
            所有日期

        Returns
        -------
        Dict[str, Any]
            回测结果
        """
        if not self.daily_values:
            logger.warning("没有回测数据")
            return {}
            
        # 创建资产价值序列
        portfolio_series = pd.Series(self.daily_values, index=self.daily_dates)
        
        # 重新索引以包含所有日期（填充缺失值）
        full_index = pd.DatetimeIndex(all_dates)
        portfolio_series = portfolio_series.reindex(full_index, method='ffill')
        
        # 计算收益
        returns = portfolio_series.pct_change().dropna()
        
        if len(returns) == 0:
            logger.warning("无有效收益数据")
            return {}
            
        # 计算基本指标
        total_return = (portfolio_series.iloc[-1] - self.initial_cash) / self.initial_cash
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        annual_volatility = returns.std() * np.sqrt(252)
        sharpe_ratio = annual_return / annual_volatility if annual_volatility > 0 else 0
        
        # 最大回撤
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # 索提诺比率
        downside_returns = returns[returns < 0]
        downside_volatility = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino_ratio = annual_return / downside_volatility if downside_volatility > 0 else 0
        
        # 卡尔玛比率
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # 胜率
        if self.trade_log:
            sell_trades = [t for t in self.trade_log if t['type'] == 'SELL']
            winning_trades = len([t for t in sell_trades if t['value'] > 0])
            total_trades = len(sell_trades)
            win_rate = winning_trades / total_trades if total_trades > 0 else 0
            
            # 平均盈亏比
            if total_trades > 0:
                profit_loss_ratios = []
                for i in range(0, len(self.trade_log) - 1, 2):
                    if i+1 < len(self.trade_log):
                        buy_trade = self.trade_log[i]
                        sell_trade = self.trade_log[i+1]
                        if buy_trade['type'] == 'BUY' and sell_trade['type'] == 'SELL':
                            profit_loss = sell_trade['value'] / buy_trade['value']
                            profit_loss_ratios.append(profit_loss)
                
                avg_profit_loss_ratio = np.mean(profit_loss_ratios) if profit_loss_ratios else 0
            else:
                avg_profit_loss_ratio = 0
        else:
            win_rate = 0
            avg_profit_loss_ratio = 0
            total_trades = 0
            
        # 基准比较
        benchmark_return = 0
        if self.benchmark and self.benchmark in self.data:
            benchmark_data = self.data[self.benchmark]
            benchmark_prices = benchmark_data['close'].reindex(all_dates, method='ffill')
            benchmark_returns = benchmark_prices.pct_change().dropna()
            
            if len(benchmark_returns) > 0:
                benchmark_total_return = (benchmark_prices.iloc[-1] - benchmark_prices.iloc[0]) / benchmark_prices.iloc[0]
                benchmark_annual_return = (1 + benchmark_total_return) ** (252 / len(benchmark_returns)) - 1
                
                # Alpha和Beta
                aligned_returns = returns.reindex(benchmark_returns.index).dropna()
                aligned_benchmark = benchmark_returns.reindex(aligned_returns.index).dropna()
                
                if len(aligned_returns) > 1 and len(aligned_benchmark) > 1:
                    cov_matrix = np.cov(aligned_returns, aligned_benchmark)
                    beta = cov_matrix[0, 1] / cov_matrix[1, 1]
                    alpha = annual_return - beta * benchmark_annual_return
                else:
                    beta = 0
                    alpha = 0
                    
                benchmark_return = benchmark_total_return
            else:
                beta = 0
                alpha = 0
        else:
            beta = 0
            alpha = 0
            
        # 汇总结果
        results = {
            'initial_cash': self.initial_cash,
            'final_portfolio_value': portfolio_series.iloc[-1],
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'avg_profit_loss_ratio': avg_profit_loss_ratio,
            'total_trades': total_trades,
            'alpha': alpha,
            'beta': beta,
            'benchmark_return': benchmark_return,
            'trade_log': self.trade_log,
            'portfolio_values': portfolio_series.tolist(),
            'dates': portfolio_series.index.tolist(),
            'positions': self.positions.copy()
        }
        
        logger.info(f"回测完成，总收益: {total_return:.2%}, 夏普比率: {sharpe_ratio:.2f}")
        
        return results
        
    def get_performance_report(self, results: Dict[str, Any]) -> str:
        """
        生成绩效报告

        Parameters
        ----------
        results : Dict[str, Any]
            回测结果

        Returns
        -------
        str
            绩效报告
        """
        if not results:
            return "无回测结果"
            
        report = f"""
        ==================== 回测绩效报告 ====================
        策略参数:
          初始资金: ¥{results['initial_cash']:,.2f}
          佣金费率: {self.commission:.4%}
          滑点: {self.slippage:.4%}
          
        收益指标:
          最终资产: ¥{results['final_portfolio_value']:,.2f}
          总收益率: {results['total_return']:.2%}
          年化收益率: {results['annual_return']:.2%}
          年化波动率: {results['annual_volatility']:.2%}
          夏普比率: {results['sharpe_ratio']:.2f}
          索提诺比率: {results['sortino_ratio']:.2f}
          卡尔玛比率: {results['calmar_ratio']:.2f}
          最大回撤: {results['max_drawdown']:.2%}
          
        风险指标:
          Alpha: {results['alpha']:.4f}
          Beta: {results['beta']:.4f}
          
        交易统计:
          总交易次数: {results['total_trades']}
          胜率: {results['win_rate']:.2%}
          平均盈亏比: {results['avg_profit_loss_ratio']:.2f}
          
        基准比较:
          基准收益率: {results['benchmark_return']:.2%}
          超额收益: {results['total_return'] - results['benchmark_return']:.2%}
        =====================================================
        """
        
        return report
        
    def plot_results(self, results: Dict[str, Any], save_path: Optional[str] = None):
        """
        绘制回测结果图表

        Parameters
        ----------
        results : Dict[str, Any]
            回测结果
        save_path : Optional[str]
            保存路径
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            sns.set_style("whitegrid")
            fig, axes = plt.subplots(3, 2, figsize=(15, 12))
            
            # 1. 资产曲线
            if 'portfolio_values' in results and 'dates' in results:
                dates = pd.to_datetime(results['dates'])
                portfolio_values = results['portfolio_values']
                
                axes[0, 0].plot(dates, portfolio_values, linewidth=2, label='Portfolio')
                axes[0, 0].set_title('Portfolio Value', fontsize=14)
                axes[0, 0].set_xlabel('Date')
                axes[0, 0].set_ylabel('Value (¥)')
                axes[0, 0].grid(True, alpha=0.3)
                axes[0, 0].legend()
                
            # 2. 回撤曲线
            if 'portfolio_values' in results:
                portfolio_series = pd.Series(results['portfolio_values'], index=dates)
                cumulative = (1 + portfolio_series.pct_change().fillna(0)).cumprod()
                running_max = cumulative.expanding().max()
                drawdown = (cumulative - running_max) / running_max
                
                axes[0, 1].fill_between(dates, drawdown * 100, 0, alpha=0.3, color='red')
                axes[0, 1].plot(dates, drawdown * 100, color='red', linewidth=1)
                axes[0, 1].set_title('Drawdown', fontsize=14)
                axes[0, 1].set_xlabel('Date')
                axes[0, 1].set_ylabel('Drawdown (%)')
                axes[0, 1].grid(True, alpha=0.3)
                
            # 3. 月度收益热力图
            if 'portfolio_values' in results and len(results['portfolio_values']) > 30:
                portfolio_series = pd.Series(results['portfolio_values'], index=dates)
                monthly_returns = portfolio_series.resample('M').last().pct_change()
                
                if len(monthly_returns) > 0:
                    monthly_returns.index = monthly_returns.index.strftime('%Y-%m')
                    monthly_matrix = monthly_returns.values.reshape(-1, 1)
                    
                    im = axes[1, 0].imshow(monthly_matrix, cmap='RdYlGn', aspect='auto')
                    axes[1, 0].set_title('Monthly Returns', fontsize=14)
                    axes[1, 0].set_yticks(range(len(monthly_returns)))
                    axes[1, 0].set_yticklabels(monthly_returns.index)
                    plt.colorbar(im, ax=axes[1, 0])
                    
            # 4. 收益分布直方图
            if 'portfolio_values' in results:
                portfolio_series = pd.Series(results['portfolio_values'], index=dates)
                daily_returns = portfolio_series.pct_change().dropna()
                
                axes[1, 1].hist(daily_returns * 100, bins=50, alpha=0.7, edgecolor='black')
                axes[1, 1].axvline(x=0, color='red', linestyle='--', linewidth=1)
                axes[1, 1].set_title('Daily Returns Distribution', fontsize=14)
                axes[1, 1].set_xlabel('Daily Return (%)')
                axes[1, 1].set_ylabel('Frequency')
                axes[1, 1].grid(True, alpha=0.3)
                
            # 5. 滚动指标
            if 'portfolio_values' in results and len(results['portfolio_values']) > 100:
                portfolio_series = pd.Series(results['portfolio_values'], index=dates)
                rolling_sharpe = portfolio_series.pct_change().rolling(window=60).mean() * np.sqrt(252) / \
                                portfolio_series.pct_change().rolling(window=60).std()
                
                axes[2, 0].plot(dates[59:], rolling_sharpe[59:], linewidth=2, color='green')
                axes[2, 0].set_title('Rolling Sharpe Ratio (60-day)', fontsize=14)
                axes[2, 0].set_xlabel('Date')
                axes[2, 0].set_ylabel('Sharpe Ratio')
                axes[2, 0].grid(True, alpha=0.3)
                
            # 6. 关键指标表格
            metrics = [
                ('总收益率', f"{results.get('total_return', 0):.2%}"),
                ('年化收益率', f"{results.get('annual_return', 0):.2%}"),
                ('年化波动率', f"{results.get('annual_volatility', 0):.2%}"),
                ('夏普比率', f"{results.get('sharpe_ratio', 0):.2f}"),
                ('最大回撤', f"{results.get('max_drawdown', 0):.2%}"),
                ('胜率', f"{results.get('win_rate', 0):.2%}"),
                ('总交易次数', f"{results.get('total_trades', 0)}"),
            ]
            
            table_data = [[m[0], m[1]] for m in metrics]
            table = axes[2, 1].table(cellText=table_data, loc='center', cellLoc='left')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 1.5)
            axes[2, 1].axis('off')
            axes[2, 1].set_title('Key Metrics', fontsize=14)
            
            plt.suptitle('Backtest Analysis Report', fontsize=16, y=1.02)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"图表已保存到: {save_path}")
                
            plt.show()
            
        except ImportError:
            logger.warning("Matplotlib未安装，无法绘图")
        except Exception as e:
            logger.error(f"绘图失败: {e}")


def main():
    """测试回测引擎"""
    # 创建示例数据
    dates = pd.date_range('2023-01-01', '2023-06-30', freq='D')
    np.random.seed(42)
    
    # 创建两只股票的数据
    df1 = pd.DataFrame({
        'open': np.random.randn(len(dates)) * 10 + 100,
        'high': np.random.randn(len(dates)) * 10 + 105,
        'low': np.random.randn(len(dates)) * 10 + 95,
        'close': np.random.randn(len(dates)) * 10 + 102,
        'volume': np.random.randint(1000000, 10000000, len(dates))
    }, index=dates)
    
    df2 = pd.DataFrame({
        'open': np.random.randn(len(dates)) * 20 + 50,
        'high': np.random.randn(len(dates)) * 20 + 55,
        'low': np.random.randn(len(dates)) * 20 + 45,
        'close': np.random.randn(len(dates)) * 20 + 52,
        'volume': np.random.randint(500000, 5000000, len(dates))
    }, index=dates)
    
    print(f"股票1数据形状: {df1.shape}")
    print(f"股票2数据形状: {df2.shape}")
    
    # 创建策略
    from ..strategy.base import MovingAverageCrossStrategy, RSIStrategy
    
    strategy1 = MovingAverageCrossStrategy(short_window=5, long_window=20)
    strategy2 = RSIStrategy(rsi_period=14, oversold=30, overbought=70)
    
    # 创建回测引擎
    engine = BacktestEngine(
        initial_cash=100000,
        commission=0.0003,
        slippage=0.0001,
        benchmark='000001'
    )
    
    # 添加数据
    engine.add_data('000001', df1)
    engine.add_data('000002', df2)
    
    # 添加策略
    engine.add_strategy('000001', strategy1)
    engine.add_strategy('000002', strategy2)
    
    # 运行回测
    results = engine.run(start_date='2023-01-15', end_date='2023-06-15')
    
    if results:
        # 生成绩效报告
        report = engine.get_performance_report(results)
        print(report)
        
        # 绘制图表
        try:
            engine.plot_results(results)
        except:
            print("绘图功能需要matplotlib库")


if __name__ == '__main__':
    main()