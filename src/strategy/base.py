from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple
import pandas as pd
import numpy as np
from loguru import logger


class BaseStrategy(ABC):
    """策略基类"""

    def __init__(self, name: str = None, params: Dict[str, Any] = None):
        """
        初始化策略

        Parameters
        ----------
        name : str
            策略名称
        params : Dict[str, Any]
            策略参数
        """
        self.name = name or self.__class__.__name__
        self.params = params or {}
        self.position = 0  # 当前持仓，0表示空仓，1表示多头，-1表示空头
        self.cash = 0  # 现金
        self.portfolio_value = 0  # 组合价值
        self.trade_log = []  # 交易日志
        self.signal_history = []  # 信号历史

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        生成交易信号

        Parameters
        ----------
        data : pd.DataFrame
            输入数据

        Returns
        -------
        pd.DataFrame
            包含信号的数据框，列'signal'：1表示买入，-1表示卖出，0表示持有
        """
        pass

    def calculate_returns(self, data: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
        """
        计算策略收益

        Parameters
        ----------
        data : pd.DataFrame
            价格数据
        signals : pd.DataFrame
            交易信号

        Returns
        -------
        pd.DataFrame
            包含策略收益的数据
        """
        if 'close' not in data.columns or 'signal' not in signals.columns:
            logger.warning("缺少必要列: 'close' 或 'signal'")
            return pd.DataFrame()

        # 确保数据对齐
        aligned_data = data.copy()
        aligned_signals = signals.reindex(aligned_data.index).fillna(0)

        # 计算策略收益
        aligned_data['strategy_return'] = aligned_signals['signal'].shift(1) * aligned_data['close'].pct_change()

        # 计算累计收益
        aligned_data['strategy_cum_return'] = (1 + aligned_data['strategy_return']).cumprod() - 1
        aligned_data['buy_hold_cum_return'] = (1 + aligned_data['close'].pct_change()).cumprod() - 1

        return aligned_data

    def backtest(self, data: pd.DataFrame, initial_cash: float = 100000,
                commission: float = 0.0003, slippage: float = 0.0001) -> Dict[str, Any]:
        """
        策略回测

        Parameters
        ----------
        data : pd.DataFrame
            价格数据
        initial_cash : float
            初始资金
        commission : float
            佣金费率
        slippage : float
            滑点

        Returns
        -------
        Dict[str, Any]
            回测结果
        """
        # 生成信号
        signals = self.generate_signals(data)
        if signals.empty or 'signal' not in signals.columns:
            logger.warning("未生成有效信号")
            return {}

        # 初始化回测变量
        cash = initial_cash
        position = 0
        portfolio_value = initial_cash
        trade_log = []
        portfolio_values = []

        # 确保数据对齐
        aligned_data = data.copy()
        aligned_signals = signals.reindex(aligned_data.index).fillna(0)

        for i in range(1, len(aligned_data)):
            date = aligned_data.index[i]
            prev_date = aligned_data.index[i-1]
            
            current_price = aligned_data['close'].iloc[i]
            signal = aligned_signals['signal'].iloc[i-1]  # 使用前一天的信号

            # 计算持仓价值
            if position != 0:
                position_value = position * current_price
            else:
                position_value = 0

            # 计算总资产
            total_value = cash + position_value
            portfolio_values.append(total_value)

            # 执行交易信号
            if signal == 1 and position == 0:  # 买入信号，当前空仓
                # 计算可买数量（考虑手续费和滑点）
                buy_price = current_price * (1 + slippage)
                max_shares = int(cash / (buy_price * (1 + commission)))
                
                if max_shares > 0:
                    cost = max_shares * buy_price * (1 + commission)
                    cash -= cost
                    position = max_shares
                    
                    trade_log.append({
                        'date': date,
                        'type': 'BUY',
                        'price': buy_price,
                        'shares': max_shares,
                        'value': cost,
                        'cash': cash,
                        'position': position
                    })

            elif signal == -1 and position > 0:  # 卖出信号，当前持有多头
                sell_price = current_price * (1 - slippage)
                proceeds = position * sell_price * (1 - commission)
                cash += proceeds
                
                trade_log.append({
                    'date': date,
                    'type': 'SELL',
                    'price': sell_price,
                    'shares': position,
                    'value': proceeds,
                    'cash': cash,
                    'position': 0
                })
                
                position = 0

        # 最后一天平仓
        if position > 0:
            last_date = aligned_data.index[-1]
            last_price = aligned_data['close'].iloc[-1]
            sell_price = last_price * (1 - slippage)
            proceeds = position * sell_price * (1 - commission)
            cash += proceeds
            
            trade_log.append({
                'date': last_date,
                'type': 'SELL',
                'price': sell_price,
                'shares': position,
                'value': proceeds,
                'cash': cash,
                'position': 0
            })
            
            position = 0

        # 计算回测指标
        portfolio_series = pd.Series(portfolio_values, index=aligned_data.index[1:])
        returns = portfolio_series.pct_change().dropna()
        
        if len(returns) == 0:
            logger.warning("无有效收益数据")
            return {}

        # 计算基本指标
        total_return = (portfolio_series.iloc[-1] - initial_cash) / initial_cash
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        annual_volatility = returns.std() * np.sqrt(252)
        sharpe_ratio = annual_return / annual_volatility if annual_volatility > 0 else 0
        
        # 最大回撤
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # 胜率
        winning_trades = len([t for t in trade_log if t['type'] == 'SELL' and 
                             t['value'] > trade_log[trade_log.index(t)-1]['value']])
        total_trades = len([t for t in trade_log if t['type'] == 'SELL'])
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        # 平均盈亏比
        if total_trades > 0:
            profit_loss_ratio = np.mean([t['value'] / trade_log[trade_log.index(t)-1]['value'] 
                                        for t in trade_log if t['type'] == 'SELL'])
        else:
            profit_loss_ratio = 0

        results = {
            'strategy_name': self.name,
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_loss_ratio': profit_loss_ratio,
            'total_trades': total_trades,
            'final_portfolio_value': portfolio_series.iloc[-1] if len(portfolio_series) > 0 else initial_cash,
            'trade_log': trade_log,
            'portfolio_values': portfolio_series.tolist(),
            'dates': portfolio_series.index.tolist()
        }

        return results

    def optimize_parameters(self, data: pd.DataFrame, 
                          param_grid: Dict[str, List[Any]],
                          metric: str = 'sharpe_ratio') -> Dict[str, Any]:
        """
        参数优化

        Parameters
        ----------
        data : pd.DataFrame
            价格数据
        param_grid : Dict[str, List[Any]]
            参数网格
        metric : str
            优化指标

        Returns
        -------
        Dict[str, Any]
            最佳参数和结果
        """
        from itertools import product
        
        best_params = {}
        best_score = -np.inf
        best_results = {}

        # 生成所有参数组合
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        
        for param_combo in product(*param_values):
            params = dict(zip(param_names, param_combo))
            
            try:
                # 创建新策略实例
                strategy = self.__class__(params=params)
                
                # 运行回测
                results = strategy.backtest(data)
                
                if results and metric in results:
                    score = results[metric]
                    
                    if score > best_score:
                        best_score = score
                        best_params = params
                        best_results = results
                        
            except Exception as e:
                logger.warning(f"参数组合 {params} 失败: {e}")
                continue

        return {
            'best_params': best_params,
            'best_score': best_score,
            'best_results': best_results
        }

    def save_results(self, results: Dict[str, Any], filepath: str):
        """
        保存回测结果

        Parameters
        ----------
        results : Dict[str, Any]
            回测结果
        filepath : str
            文件路径
        """
        import json
        
        try:
            # 转换不可序列化的对象
            serializable_results = {}
            for key, value in results.items():
                if key in ['trade_log', 'portfolio_values', 'dates']:
                    serializable_results[key] = value
                elif isinstance(value, (int, float, str, bool, type(None))):
                    serializable_results[key] = value
                else:
                    serializable_results[key] = str(value)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(serializable_results, f, ensure_ascii=False, indent=2)
            
            logger.info(f"结果已保存到: {filepath}")
            
        except Exception as e:
            logger.error(f"保存结果失败: {e}")

    def plot_results(self, results: Dict[str, Any], save_path: Optional[str] = None):
        """
        绘制回测结果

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
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # 1. 资产曲线
            if 'portfolio_values' in results and 'dates' in results:
                dates = pd.to_datetime(results['dates'])
                portfolio_values = results['portfolio_values']
                
                axes[0, 0].plot(dates, portfolio_values, linewidth=2)
                axes[0, 0].set_title('Portfolio Value Over Time', fontsize=14)
                axes[0, 0].set_xlabel('Date')
                axes[0, 0].set_ylabel('Portfolio Value')
                axes[0, 0].grid(True, alpha=0.3)
            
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
                monthly_returns.index = monthly_returns.index.strftime('%Y-%m')
                
                monthly_matrix = monthly_returns.values.reshape(-1, 1)
                im = axes[1, 0].imshow(monthly_matrix, cmap='RdYlGn', aspect='auto')
                axes[1, 0].set_title('Monthly Returns', fontsize=14)
                axes[1, 0].set_yticks(range(len(monthly_returns)))
                axes[1, 0].set_yticklabels(monthly_returns.index)
                plt.colorbar(im, ax=axes[1, 0])
            
            # 4. 关键指标
            metrics_text = f"""
            Strategy: {results.get('strategy_name', 'N/A')}
            Total Return: {results.get('total_return', 0):.2%}
            Annual Return: {results.get('annual_return', 0):.2%}
            Annual Volatility: {results.get('annual_volatility', 0):.2%}
            Sharpe Ratio: {results.get('sharpe_ratio', 0):.2f}
            Max Drawdown: {results.get('max_drawdown', 0):.2%}
            Win Rate: {results.get('win_rate', 0):.2%}
            Total Trades: {results.get('total_trades', 0)}
            """
            
            axes[1, 1].text(0.1, 0.5, metrics_text, fontsize=12, 
                           verticalalignment='center', family='monospace')
            axes[1, 1].axis('off')
            
            plt.suptitle(f'Backtest Results - {self.name}', fontsize=16, y=1.02)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"图表已保存到: {save_path}")
            
            plt.show()
            
        except ImportError:
            logger.warning("Matplotlib未安装，无法绘图")
        except Exception as e:
            logger.error(f"绘图失败: {e}")


class MovingAverageCrossStrategy(BaseStrategy):
    """移动平均线交叉策略"""

    def __init__(self, short_window: int = 10, long_window: int = 30, **kwargs):
        """
        初始化移动平均线交叉策略

        Parameters
        ----------
        short_window : int
            短期移动平均窗口
        long_window : int
            长期移动平均窗口
        """
        params = {
            'short_window': short_window,
            'long_window': long_window
        }
        params.update(kwargs)
        super().__init__(name='MovingAverageCross', params=params)

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成移动平均线交叉信号"""
        if 'close' not in data.columns:
            logger.warning("数据缺少'close'列")
            return pd.DataFrame()

        df = data.copy()
        
        # 计算移动平均线
        short_window = self.params.get('short_window', 10)
        long_window = self.params.get('long_window', 30)
        
        df['short_ma'] = df['close'].rolling(window=short_window).mean()
        df['long_ma'] = df['close'].rolling(window=long_window).mean()
        
        # 生成信号
        df['signal'] = 0
        df.loc[df['short_ma'] > df['long_ma'], 'signal'] = 1  # 金叉买入
        df.loc[df['short_ma'] < df['long_ma'], 'signal'] = -1  # 死叉卖出
        
        # 确保信号为整数
        df['signal'] = df['signal'].astype(int)
        
        return df[['signal']]


class RSIStrategy(BaseStrategy):
    """RSI策略"""

    def __init__(self, rsi_period: int = 14, oversold: int = 30, 
                 overbought: int = 70, **kwargs):
        """
        初始化RSI策略

        Parameters
        ----------
        rsi_period : int
            RSI计算周期
        oversold : int
            超卖阈值
        overbought : int
            超买阈值
        """
        params = {
            'rsi_period': rsi_period,
            'oversold': oversold,
            'overbought': overbought
        }
        params.update(kwargs)
        super().__init__(name='RSI', params=params)

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成RSI信号"""
        if 'close' not in data.columns:
            logger.warning("数据缺少'close'列")
            return pd.DataFrame()

        df = data.copy()
        
        # 计算RSI
        from ..strategy.indicators import TechnicalIndicators
        rsi_period = self.params.get('rsi_period', 14)
        df['rsi'] = TechnicalIndicators.rsi(df, 'close', rsi_period)
        
        # 生成信号
        oversold = self.params.get('oversold', 30)
        overbought = self.params.get('overbought', 70)
        
        df['signal'] = 0
        df.loc[df['rsi'] < oversold, 'signal'] = 1  # 超卖买入
        df.loc[df['rsi'] > overbought, 'signal'] = -1  # 超买卖出
        
        # 确保信号为整数
        df['signal'] = df['signal'].astype(int)
        
        return df[['signal']]


def main():
    """测试策略基类"""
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

    print(f"数据形状: {df.shape}")

    # 测试移动平均线交叉策略
    ma_strategy = MovingAverageCrossStrategy(short_window=10, long_window=30)
    signals = ma_strategy.generate_signals(df)
    
    print(f"\n移动平均线交叉策略信号:")
    print(signals['signal'].value_counts())
    
    # 运行回测
    results = ma_strategy.backtest(df)
    
    if results:
        print(f"\n回测结果:")
        print(f"总收益: {results['total_return']:.2%}")
        print(f"年化收益: {results['annual_return']:.2%}")
        print(f"夏普比率: {results['sharpe_ratio']:.2f}")
        print(f"最大回撤: {results['max_drawdown']:.2%}")
        print(f"交易次数: {results['total_trades']}")

    # 测试参数优化
    param_grid = {
        'short_window': [5, 10, 20],
        'long_window': [20, 30, 50]
    }
    
    optimization_results = ma_strategy.optimize_parameters(df, param_grid)
    
    print(f"\n参数优化结果:")
    print(f"最佳参数: {optimization_results['best_params']}")
    print(f"最佳夏普比率: {optimization_results['best_score']:.2f}")


if __name__ == '__main__':
    main()