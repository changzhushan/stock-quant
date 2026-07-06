#!/usr/bin/env python3
"""
高级交易策略
包含均值回归、动量、布林带、海龟交易等经典策略
"""

from typing import Dict, Any
import pandas as pd
import numpy as np
from loguru import logger

from .base import BaseStrategy


class MeanReversionStrategy(BaseStrategy):
    """
    均值回归策略
    
    基于价格偏离移动平均线的程度进行交易
    当价格低于移动平均线一定比例时买入，高于一定比例时卖出
    """
    
    def __init__(self, ma_window=20, zscore_threshold=2.0, **kwargs):
        """
        初始化均值回归策略
        
        Parameters
        ----------
        ma_window : int
            移动平均窗口
        zscore_threshold : float
            Z-score阈值，当价格偏离超过该阈值时触发交易
        """
        params = {
            'ma_window': ma_window,
            'zscore_threshold': zscore_threshold
        }
        params.update(kwargs)
        super().__init__(name='MeanReversion', params=params)
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        生成均值回归信号
        
        计算价格相对于移动平均线的Z-score
        Z-score < -threshold: 买入信号 (1)
        Z-score > threshold: 卖出信号 (-1)
        其他: 持有 (0)
        """
        close_prices = data['close']
        ma_window = self.params['ma_window']
        threshold = self.params['zscore_threshold']
        
        # 计算移动平均和标准差
        moving_avg = close_prices.rolling(window=ma_window).mean()
        moving_std = close_prices.rolling(window=ma_window).std()
        
        # 计算Z-score
        zscore = (close_prices - moving_avg) / moving_std
        
        # 生成信号
        signals = pd.DataFrame(index=data.index, columns=['signal'])
        signals['signal'] = 0  # 默认持有
        
        # 买入信号：价格显著低于均值 (Z-score < -threshold)
        buy_signals = zscore < -threshold
        signals.loc[buy_signals, 'signal'] = 1
        
        # 卖出信号：价格显著高于均值 (Z-score > threshold)
        sell_signals = zscore > threshold
        signals.loc[sell_signals, 'signal'] = -1
        
        # 记录信号
        self.signal_history.append({
            'date': data.index[-1] if len(data) > 0 else None,
            'signal': signals['signal'].iloc[-1] if len(signals) > 0 else 0,
            'zscore': zscore.iloc[-1] if len(zscore) > 0 else 0
        })
        
        logger.info(f"均值回归策略生成信号: 买入{sum(signals['signal'] == 1)}个, 卖出{sum(signals['signal'] == -1)}个")
        return signals


class MomentumStrategy(BaseStrategy):
    """
    动量策略
    
    基于价格动量进行交易
    当短期动量超过长期动量时买入，反之卖出
    """
    
    def __init__(self, short_window=10, long_window=30, momentum_threshold=0.02, **kwargs):
        """
        初始化动量策略
        
        Parameters
        ----------
        short_window : int
            短期动量窗口
        long_window : int
            长期动量窗口
        momentum_threshold : float
            动量阈值，当动量差超过该阈值时触发交易
        """
        params = {
            'short_window': short_window,
            'long_window': long_window,
            'momentum_threshold': momentum_threshold
        }
        params.update(kwargs)
        super().__init__(name='Momentum', params=params)
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        生成动量信号
        
        计算短期和长期动量（收益率）
        短期动量 > 长期动量 + threshold: 买入信号 (1)
        短期动量 < 长期动量 - threshold: 卖出信号 (-1)
        其他: 持有 (0)
        """
        close_prices = data['close']
        short_window = self.params['short_window']
        long_window = self.params['long_window']
        threshold = self.params['momentum_threshold']
        
        # 计算短期和长期动量（收益率）
        short_momentum = close_prices.pct_change(periods=short_window)
        long_momentum = close_prices.pct_change(periods=long_window)
        
        # 计算动量差
        momentum_diff = short_momentum - long_momentum
        
        # 生成信号
        signals = pd.DataFrame(index=data.index, columns=['signal'])
        signals['signal'] = 0  # 默认持有
        
        # 买入信号：短期动量显著高于长期动量
        buy_signals = momentum_diff > threshold
        signals.loc[buy_signals, 'signal'] = 1
        
        # 卖出信号：短期动量显著低于长期动量
        sell_signals = momentum_diff < -threshold
        signals.loc[sell_signals, 'signal'] = -1
        
        # 记录信号
        self.signal_history.append({
            'date': data.index[-1] if len(data) > 0 else None,
            'signal': signals['signal'].iloc[-1] if len(signals) > 0 else 0,
            'momentum_diff': momentum_diff.iloc[-1] if len(momentum_diff) > 0 else 0
        })
        
        logger.info(f"动量策略生成信号: 买入{sum(signals['signal'] == 1)}个, 卖出{sum(signals['signal'] == -1)}个")
        return signals


class BollingerBandsStrategy(BaseStrategy):
    """
    布林带策略
    
    基于布林带进行交易
    当价格触及下轨时买入，触及上轨时卖出
    """
    
    def __init__(self, bb_window=20, bb_std=2.0, **kwargs):
        """
        初始化布林带策略
        
        Parameters
        ----------
        bb_window : int
            布林带窗口
        bb_std : float
            布林带标准差倍数
        """
        params = {
            'bb_window': bb_window,
            'bb_std': bb_std
        }
        params.update(kwargs)
        super().__init__(name='BollingerBands', params=params)
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        生成布林带信号
        
        计算布林带上下轨
        价格 <= 下轨: 买入信号 (1)
        价格 >= 上轨: 卖出信号 (-1)
        其他: 持有 (0)
        """
        close_prices = data['close']
        bb_window = self.params['bb_window']
        bb_std = self.params['bb_std']
        
        # 计算布林带
        middle_band = close_prices.rolling(window=bb_window).mean()
        std = close_prices.rolling(window=bb_window).std()
        upper_band = middle_band + (std * bb_std)
        lower_band = middle_band - (std * bb_std)
        
        # 生成信号
        signals = pd.DataFrame(index=data.index, columns=['signal'])
        signals['signal'] = 0  # 默认持有
        
        # 买入信号：价格触及或低于下轨
        buy_signals = close_prices <= lower_band
        signals.loc[buy_signals, 'signal'] = 1
        
        # 卖出信号：价格触及或高于上轨
        sell_signals = close_prices >= upper_band
        signals.loc[sell_signals, 'signal'] = -1
        
        # 记录信号
        self.signal_history.append({
            'date': data.index[-1] if len(data) > 0 else None,
            'signal': signals['signal'].iloc[-1] if len(signals) > 0 else 0,
            'price': close_prices.iloc[-1] if len(close_prices) > 0 else 0,
            'upper_band': upper_band.iloc[-1] if len(upper_band) > 0 else 0,
            'lower_band': lower_band.iloc[-1] if len(lower_band) > 0 else 0
        })
        
        logger.info(f"布林带策略生成信号: 买入{sum(signals['signal'] == 1)}个, 卖出{sum(signals['signal'] == -1)}个")
        return signals


class TurtleTradingStrategy(BaseStrategy):
    """
    海龟交易策略
    
    经典的趋势跟踪策略，基于突破进行交易
    """
    
    def __init__(self, entry_window=20, exit_window=10, atr_window=14, 
                 atr_multiplier=2.0, position_size_pct=0.01, **kwargs):
        """
        初始化海龟交易策略
        
        Parameters
        ----------
        entry_window : int
            入场突破窗口
        exit_window : int
            出场突破窗口
        atr_window : int
            ATR计算窗口
        atr_multiplier : float
            ATR乘数，用于计算止损
        position_size_pct : float
            仓位大小百分比
        """
        params = {
            'entry_window': entry_window,
            'exit_window': exit_window,
            'atr_window': atr_window,
            'atr_multiplier': atr_multiplier,
            'position_size_pct': position_size_pct
        }
        params.update(kwargs)
        super().__init__(name='TurtleTrading', params=params)
        
        # 海龟策略特定状态
        self.position_size = 0
        self.stop_loss = 0
        self.entry_price = 0
        self.in_position = False
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        生成海龟交易信号
        
        基于突破系统：
        1. 入场：价格突破entry_window日内最高点（做多）或最低点（做空）
        2. 出场：价格突破exit_window日内最低点（做多）或最高点（做空）
        3. 止损：基于ATR的动态止损
        """
        high_prices = data['high']
        low_prices = data['low']
        close_prices = data['close']
        
        entry_window = self.params['entry_window']
        exit_window = self.params['exit_window']
        atr_window = self.params['atr_window']
        atr_multiplier = self.params['atr_multiplier']
        
        # 计算突破点
        entry_high = high_prices.rolling(window=entry_window).max()
        entry_low = low_prices.rolling(window=entry_window).min()
        exit_high = high_prices.rolling(window=exit_window).max()
        exit_low = low_prices.rolling(window=exit_window).min()
        
        # 计算ATR（平均真实波幅）
        tr1 = high_prices - low_prices
        tr2 = abs(high_prices - close_prices.shift())
        tr3 = abs(low_prices - close_prices.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=atr_window).mean()
        
        # 生成信号
        signals = pd.DataFrame(index=data.index, columns=['signal'])
        signals['signal'] = 0
        
        # 入场信号
        long_entry = close_prices > entry_high.shift(1)
        short_entry = close_prices < entry_low.shift(1)
        
        # 出场信号
        long_exit = close_prices < exit_low.shift(1)
        short_exit = close_prices > exit_high.shift(1)
        
        # 生成交易信号
        for i in range(1, len(signals)):
            if not self.in_position:
                # 没有持仓，检查入场信号
                if long_entry.iloc[i]:
                    signals.iloc[i] = 1  # 做多
                    self.in_position = True
                    self.position_size = self.params['position_size_pct']
                    self.entry_price = close_prices.iloc[i]
                    self.stop_loss = self.entry_price - (atr.iloc[i] * atr_multiplier)
                elif short_entry.iloc[i]:
                    signals.iloc[i] = -1  # 做空
                    self.in_position = True
                    self.position_size = self.params['position_size_pct']
                    self.entry_price = close_prices.iloc[i]
                    self.stop_loss = self.entry_price + (atr.iloc[i] * atr_multiplier)
            else:
                # 有持仓，检查出场信号
                if (signals['signal'].iloc[i-1] == 1 and (long_exit.iloc[i] or close_prices.iloc[i] < self.stop_loss)):
                    signals.iloc[i] = -1  # 平多仓
                    self.in_position = False
                elif (signals['signal'].iloc[i-1] == -1 and (short_exit.iloc[i] or close_prices.iloc[i] > self.stop_loss)):
                    signals.iloc[i] = 1  # 平空仓
                    self.in_position = False
        
        # 记录信号
        self.signal_history.append({
            'date': data.index[-1] if len(data) > 0 else None,
            'signal': signals['signal'].iloc[-1] if len(signals) > 0 else 0,
            'in_position': self.in_position,
            'stop_loss': self.stop_loss
        })
        
        logger.info(f"海龟交易策略生成信号: 买入{sum(signals['signal'] == 1)}个, 卖出{sum(signals['signal'] == -1)}个")
        return signals


# 策略工厂函数，便于创建策略实例
def create_strategy(strategy_name: str, **params) -> BaseStrategy:
    """
    根据策略名称创建策略实例
    
    Parameters
    ----------
    strategy_name : str
        策略名称，可选值: 'mean_reversion', 'momentum', 'bollinger_bands', 'turtle_trading'
    **params : dict
        策略参数
    
    Returns
    -------
    BaseStrategy
        策略实例
    """
    strategies = {
        'mean_reversion': MeanReversionStrategy,
        'momentum': MomentumStrategy,
        'bollinger_bands': BollingerBandsStrategy,
        'turtle_trading': TurtleTradingStrategy
    }
    
    if strategy_name not in strategies:
        raise ValueError(f"未知策略名称: {strategy_name}。可用策略: {list(strategies.keys())}")
    
    return strategies[strategy_name](**params)