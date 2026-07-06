import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, Tuple, List
from loguru import logger


class TechnicalIndicators:
    """技术指标计算器"""

    @staticmethod
    def moving_average(df: pd.DataFrame, price_col: str = 'close', 
                      window: int = 20, ma_type: str = 'sma') -> pd.Series:
        """
        计算移动平均线

        Parameters
        ----------
        df : pd.DataFrame
            数据
        price_col : str
            价格列名
        window : int
            窗口大小
        ma_type : str
            移动平均类型：'sma'（简单移动平均）, 'ema'（指数移动平均）, 
                       'wma'（加权移动平均）, 'hma'（赫尔移动平均）

        Returns
        -------
        pd.Series
            移动平均线
        """
        if price_col not in df.columns:
            raise ValueError(f"价格列 '{price_col}' 不存在")

        prices = df[price_col]

        if ma_type == 'sma':
            return prices.rolling(window=window).mean()
        elif ma_type == 'ema':
            return prices.ewm(span=window, adjust=False).mean()
        elif ma_type == 'wma':
            weights = np.arange(1, window + 1)
            def wma(x):
                return np.sum(weights * x) / weights.sum()
            return prices.rolling(window=window).apply(wma, raw=True)
        elif ma_type == 'hma':
            # 赫尔移动平均
            half_length = window // 2
            sqrt_length = int(np.sqrt(window))
            
            wma_half = TechnicalIndicators.moving_average(
                df, price_col, half_length, 'wma'
            )
            wma_full = TechnicalIndicators.moving_average(
                df, price_col, window, 'wma'
            )
            
            hma_series = 2 * wma_half - wma_full
            return TechnicalIndicators.moving_average(
                pd.DataFrame({price_col: hma_series}), price_col, sqrt_length, 'wma'
            )
        else:
            raise ValueError(f"不支持的移动平均类型: {ma_type}")

    @staticmethod
    def rsi(df: pd.DataFrame, price_col: str = 'close', window: int = 14) -> pd.Series:
        """
        计算相对强弱指数 (RSI)

        Parameters
        ----------
        df : pd.DataFrame
            数据
        price_col : str
            价格列名
        window : int
            窗口大小

        Returns
        -------
        pd.Series
            RSI值
        """
        if price_col not in df.columns:
            raise ValueError(f"价格列 '{price_col}' 不存在")

        prices = df[price_col]
        delta = prices.diff()

        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()

        rs = gain / (loss + 1e-10)  # 避免除零
        rsi = 100 - (100 / (1 + rs))

        return rsi

    @staticmethod
    def macd(df: pd.DataFrame, price_col: str = 'close', 
            fast_period: int = 12, slow_period: int = 26, 
            signal_period: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        计算MACD指标

        Parameters
        ----------
        df : pd.DataFrame
            数据
        price_col : str
            价格列名
        fast_period : int
            快线周期
        slow_period : int
            慢线周期
        signal_period : int
            信号线周期

        Returns
        -------
        Tuple[pd.Series, pd.Series, pd.Series]
            MACD线, 信号线, 柱状图
        """
        if price_col not in df.columns:
            raise ValueError(f"价格列 '{price_col}' 不存在")

        prices = df[price_col]

        # 计算EMA
        ema_fast = prices.ewm(span=fast_period, adjust=False).mean()
        ema_slow = prices.ewm(span=slow_period, adjust=False).mean()

        # MACD线
        macd_line = ema_fast - ema_slow

        # 信号线
        signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()

        # 柱状图
        histogram = macd_line - signal_line

        return macd_line, signal_line, histogram

    @staticmethod
    def bollinger_bands(df: pd.DataFrame, price_col: str = 'close', 
                       window: int = 20, num_std: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        计算布林带

        Parameters
        ----------
        df : pd.DataFrame
            数据
        price_col : str
            价格列名
        window : int
            窗口大小
        num_std : float
            标准差倍数

        Returns
        -------
        Tuple[pd.Series, pd.Series, pd.Series]
            上轨, 中轨, 下轨
        """
        if price_col not in df.columns:
            raise ValueError(f"价格列 '{price_col}' 不存在")

        prices = df[price_col]

        # 中轨（移动平均）
        middle_band = prices.rolling(window=window).mean()

        # 标准差
        rolling_std = prices.rolling(window=window).std()

        # 上下轨
        upper_band = middle_band + (rolling_std * num_std)
        lower_band = middle_band - (rolling_std * num_std)

        return upper_band, middle_band, lower_band

    @staticmethod
    def stochastic_oscillator(df: pd.DataFrame, high_col: str = 'high', 
                            low_col: str = 'low', close_col: str = 'close',
                            k_window: int = 14, d_window: int = 3) -> Tuple[pd.Series, pd.Series]:
        """
        计算随机指标

        Parameters
        ----------
        df : pd.DataFrame
            数据
        high_col : str
            最高价列名
        low_col : str
            最低价列名
        close_col : str
            收盘价列名
        k_window : int
            K值窗口
        d_window : int
            D值窗口

        Returns
        -------
        Tuple[pd.Series, pd.Series]
            K值, D值
        """
        for col in [high_col, low_col, close_col]:
            if col not in df.columns:
                raise ValueError(f"列 '{col}' 不存在")

        high = df[high_col]
        low = df[low_col]
        close = df[close_col]

        # 计算最低价和最高价的滚动窗口
        lowest_low = low.rolling(window=k_window).min()
        highest_high = high.rolling(window=k_window).max()

        # K值
        k_value = 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-10)

        # D值（K值的移动平均）
        d_value = k_value.rolling(window=d_window).mean()

        return k_value, d_value

    @staticmethod
    def atr(df: pd.DataFrame, high_col: str = 'high', low_col: str = 'low', 
           close_col: str = 'close', window: int = 14) -> pd.Series:
        """
        计算平均真实波幅 (ATR)

        Parameters
        ----------
        df : pd.DataFrame
            数据
        high_col : str
            最高价列名
        low_col : str
            最低价列名
        close_col : str
            收盘价列名
        window : int
            窗口大小

        Returns
        -------
        pd.Series
            ATR值
        """
        for col in [high_col, low_col, close_col]:
            if col not in df.columns:
                raise ValueError(f"列 '{col}' 不存在")

        high = df[high_col]
        low = df[low_col]
        close = df[close_col]

        # 计算真实波幅
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # 计算平均真实波幅
        atr_value = tr.rolling(window=window).mean()

        return atr_value

    @staticmethod
    def cci(df: pd.DataFrame, high_col: str = 'high', low_col: str = 'low',
           close_col: str = 'close', window: int = 20) -> pd.Series:
        """
        计算商品通道指数 (CCI)

        Parameters
        ----------
        df : pd.DataFrame
            数据
        high_col : str
            最高价列名
        low_col : str
            最低价列名
        close_col : str
            收盘价列名
        window : int
            窗口大小

        Returns
        -------
        pd.Series
            CCI值
        """
        for col in [high_col, low_col, close_col]:
            if col not in df.columns:
                raise ValueError(f"列 '{col}' 不存在")

        high = df[high_col]
        low = df[low_col]
        close = df[close_col]

        # 典型价格
        typical_price = (high + low + close) / 3

        # 移动平均
        sma_tp = typical_price.rolling(window=window).mean()

        # 平均偏差
        mean_deviation = (typical_price - sma_tp).abs().rolling(window=window).mean()

        # CCI
        cci_value = (typical_price - sma_tp) / (0.015 * mean_deviation + 1e-10)

        return cci_value

    @staticmethod
    def obv(df: pd.DataFrame, close_col: str = 'close', volume_col: str = 'volume') -> pd.Series:
        """
        计算能量潮 (OBV)

        Parameters
        ----------
        df : pd.DataFrame
            数据
        close_col : str
            收盘价列名
        volume_col : str
            成交量列名

        Returns
        -------
        pd.Series
            OBV值
        """
        for col in [close_col, volume_col]:
            if col not in df.columns:
                raise ValueError(f"列 '{col}' 不存在")

        close = df[close_col]
        volume = df[volume_col]

        # 计算价格变化方向
        price_change = close.diff()
        direction = np.where(price_change > 0, 1, np.where(price_change < 0, -1, 0))

        # 计算OBV
        obv_value = (direction * volume).cumsum()

        return obv_value

    @staticmethod
    def williams_r(df: pd.DataFrame, high_col: str = 'high', low_col: str = 'low',
                  close_col: str = 'close', window: int = 14) -> pd.Series:
        """
        计算威廉指标 (%R)

        Parameters
        ----------
        df : pd.DataFrame
            数据
        high_col : str
            最高价列名
        low_col : str
            最低价列名
        close_col : str
            收盘价列名
        window : int
            窗口大小

        Returns
        -------
        pd.Series
            威廉指标值
        """
        for col in [high_col, low_col, close_col]:
            if col not in df.columns:
                raise ValueError(f"列 '{col}' 不存在")

        high = df[high_col]
        low = df[low_col]
        close = df[close_col]

        # 计算最高价和最低价的滚动窗口
        highest_high = high.rolling(window=window).max()
        lowest_low = low.rolling(window=window).min()

        # 威廉指标
        williams_r_value = -100 * (highest_high - close) / (highest_high - lowest_low + 1e-10)

        return williams_r_value

    @staticmethod
    def adx(df: pd.DataFrame, high_col: str = 'high', low_col: str = 'low',
           close_col: str = 'close', window: int = 14) -> pd.Series:
        """
        计算平均趋向指数 (ADX)

        Parameters
        ----------
        df : pd.DataFrame
            数据
        high_col : str
            最高价列名
        low_col : str
            最低价列名
        close_col : str
            收盘价列名
        window : int
            窗口大小

        Returns
        -------
        pd.Series
            ADX值
        """
        for col in [high_col, low_col, close_col]:
            if col not in df.columns:
                raise ValueError(f"列 '{col}' 不存在")

        high = df[high_col]
        low = df[low_col]
        close = df[close_col]

        # 计算方向移动
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

        # 计算真实波幅
        tr = TechnicalIndicators.atr(df, high_col, low_col, close_col, window)

        # 计算方向指标
        plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(window=window).mean() / tr
        minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(window=window).mean() / tr

        # 计算方向指数
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)

        # 计算ADX
        adx_value = dx.rolling(window=window).mean()

        return adx_value

    @staticmethod
    def ichimoku_cloud(df: pd.DataFrame, high_col: str = 'high', low_col: str = 'low',
                      tenkan_period: int = 9, kijun_period: int = 26,
                      senkou_span_b_period: int = 52, displacement: int = 26) -> Dict[str, pd.Series]:
        """
        计算一目均衡表 (Ichimoku Cloud)

        Parameters
        ----------
        df : pd.DataFrame
            数据
        high_col : str
            最高价列名
        low_col : str
            最低价列名
        tenkan_period : int
            转换线周期
        kijun_period : int
            基准线周期
        senkou_span_b_period : int
            先行带B周期
        displacement : int
            位移周期

        Returns
        -------
        Dict[str, pd.Series]
            一目均衡表各线
        """
        for col in [high_col, low_col]:
            if col not in df.columns:
                raise ValueError(f"列 '{col}' 不存在")

        high = df[high_col]
        low = df[low_col]

        # 转换线 (Tenkan-sen)
        tenkan_sen = (high.rolling(window=tenkan_period).max() + 
                     low.rolling(window=tenkan_period).min()) / 2

        # 基准线 (Kijun-sen)
        kijun_sen = (high.rolling(window=kijun_period).max() + 
                    low.rolling(window=kijun_period).min()) / 2

        # 先行带A (Senkou Span A)
        senkou_span_a = ((tenkan_sen + kijun_sen) / 2).shift(displacement)

        # 先行带B (Senkou Span B)
        senkou_span_b = ((high.rolling(window=senkou_span_b_period).max() + 
                         low.rolling(window=senkou_span_b_period).min()) / 2).shift(displacement)

        # 迟行带 (Chikou Span)
        close = df.get('close')
        if close is not None:
            chikou_span = close.shift(-displacement)
        else:
            chikou_span = pd.Series(index=df.index, dtype=float)

        return {
            'tenkan_sen': tenkan_sen,
            'kijun_sen': kijun_sen,
            'senkou_span_a': senkou_span_a,
            'senkou_span_b': senkou_span_b,
            'chikou_span': chikou_span
        }

    @staticmethod
    def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有技术指标

        Parameters
        ----------
        df : pd.DataFrame
            数据

        Returns
        -------
        pd.DataFrame
            包含所有技术指标的数据
        """
        if df.empty:
            return df

        result_df = df.copy()

        try:
            # 移动平均线
            result_df['ma5'] = TechnicalIndicators.moving_average(result_df, 'close', 5, 'sma')
            result_df['ma10'] = TechnicalIndicators.moving_average(result_df, 'close', 10, 'sma')
            result_df['ma20'] = TechnicalIndicators.moving_average(result_df, 'close', 20, 'sma')
            result_df['ma60'] = TechnicalIndicators.moving_average(result_df, 'close', 60, 'sma')

            # RSI
            result_df['rsi_14'] = TechnicalIndicators.rsi(result_df, 'close', 14)

            # MACD
            macd_line, signal_line, histogram = TechnicalIndicators.macd(result_df, 'close')
            result_df['macd'] = macd_line
            result_df['macd_signal'] = signal_line
            result_df['macd_hist'] = histogram

            # 布林带
            bb_upper, bb_middle, bb_lower = TechnicalIndicators.bollinger_bands(result_df, 'close')
            result_df['bb_upper'] = bb_upper
            result_df['bb_middle'] = bb_middle
            result_df['bb_lower'] = bb_lower
            result_df['bb_width'] = bb_upper - bb_lower
            result_df['bb_position'] = (result_df['close'] - bb_lower) / (bb_upper - bb_lower + 1e-10)

            # 随机指标
            if all(col in result_df.columns for col in ['high', 'low', 'close']):
                stoch_k, stoch_d = TechnicalIndicators.stochastic_oscillator(result_df)
                result_df['stoch_k'] = stoch_k
                result_df['stoch_d'] = stoch_d

            # ATR
            if all(col in result_df.columns for col in ['high', 'low', 'close']):
                result_df['atr_14'] = TechnicalIndicators.atr(result_df)

            # CCI
            if all(col in result_df.columns for col in ['high', 'low', 'close']):
                result_df['cci_20'] = TechnicalIndicators.cci(result_df)

            # OBV
            if 'volume' in result_df.columns:
                result_df['obv'] = TechnicalIndicators.obv(result_df)

            # 威廉指标
            if all(col in result_df.columns for col in ['high', 'low', 'close']):
                result_df['williams_r_14'] = TechnicalIndicators.williams_r(result_df)

            logger.info(f"计算了 {len(result_df.columns) - len(df.columns)} 个技术指标")

        except Exception as e:
            logger.error(f"计算技术指标失败: {e}")

        return result_df


def main():
    """测试技术指标计算"""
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
    print(df[['close', 'volume']].head())

    # 计算单个指标
    ma20 = TechnicalIndicators.moving_average(df, 'close', 20, 'sma')
    rsi14 = TechnicalIndicators.rsi(df, 'close', 14)
    
    print(f"\nMA20 (前5个值): {ma20.head()}")
    print(f"RSI14 (前5个值): {rsi14.head()}")

    # 计算所有指标
    df_with_indicators = TechnicalIndicators.calculate_all_indicators(df)
    
    print(f"\n包含指标的数据形状: {df_with_indicators.shape}")
    print("新增的指标列:", [col for col in df_with_indicators.columns if col not in df.columns])
    
    # 显示部分指标
    indicator_cols = ['close', 'ma20', 'rsi_14', 'macd', 'bb_upper', 'bb_lower']
    available_cols = [col for col in indicator_cols if col in df_with_indicators.columns]
    print(df_with_indicators[available_cols].head(10))


if __name__ == '__main__':
    main()