import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from loguru import logger
import warnings
warnings.filterwarnings('ignore')


class DataProcessor:
    """数据处理器"""

    def __init__(self):
        pass

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        数据清洗

        Parameters
        ----------
        df : pd.DataFrame
            原始数据

        Returns
        -------
        pd.DataFrame
            清洗后的数据
        """
        if df.empty:
            return df

        df_clean = df.copy()

        # 1. 处理缺失值
        # 检查是否有缺失值
        missing_cols = df_clean.columns[df_clean.isnull().any()].tolist()
        if missing_cols:
            logger.warning(f"发现缺失值列: {missing_cols}")

            # 对于价格数据，使用前向填充
            price_cols = ['open', 'high', 'low', 'close']
            for col in price_cols:
                if col in df_clean.columns:
                    df_clean[col] = df_clean[col].fillna(method='ffill')

            # 对于交易量数据，使用0填充
            volume_cols = ['volume', 'amount']
            for col in volume_cols:
                if col in df_clean.columns:
                    df_clean[col] = df_clean[col].fillna(0)

        # 2. 处理异常值（使用3σ原则）
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col in ['volume', 'amount']:
                continue  # 交易量数据不处理异常值

            mean = df_clean[col].mean()
            std = df_clean[col].std()
            upper = mean + 3 * std
            lower = mean - 3 * std

            # 将异常值替换为边界值
            df_clean[col] = np.where(df_clean[col] > upper, upper, df_clean[col])
            df_clean[col] = np.where(df_clean[col] < lower, lower, df_clean[col])

        # 3. 确保价格数据为正数
        price_cols = ['open', 'high', 'low', 'close']
        for col in price_cols:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].abs()

        # 4. 确保high >= low, high >= close, low <= close等
        if all(col in df_clean.columns for col in ['high', 'low']):
            df_clean['high'] = df_clean[['high', 'low']].max(axis=1)
            df_clean['low'] = df_clean[['high', 'low']].min(axis=1)

        if all(col in df_clean.columns for col in ['high', 'close']):
            df_clean['high'] = df_clean[['high', 'close']].max(axis=1)

        if all(col in df_clean.columns for col in ['low', 'close']):
            df_clean['low'] = df_clean[['low', 'close']].min(axis=1)

        # 5. 确保日期索引排序
        df_clean = df_clean.sort_index()

        logger.info(f"数据清洗完成，原始行数: {len(df)}，清洗后行数: {len(df_clean)}")
        return df_clean

    def calculate_returns(self, df: pd.DataFrame, price_col: str = 'close') -> pd.DataFrame:
        """
        计算收益率

        Parameters
        ----------
        df : pd.DataFrame
            价格数据
        price_col : str
            价格列名

        Returns
        -------
        pd.DataFrame
            包含收益率的数据
        """
        if df.empty or price_col not in df.columns:
            return df

        df_returns = df.copy()

        # 日收益率
        df_returns['daily_return'] = df_returns[price_col].pct_change()

        # 对数收益率
        df_returns['log_return'] = np.log(df_returns[price_col] / df_returns[price_col].shift(1))

        # 累计收益率
        df_returns['cumulative_return'] = (1 + df_returns['daily_return']).cumprod() - 1

        # 滚动收益率（5日、20日）
        df_returns['return_5d'] = df_returns[price_col].pct_change(5)
        df_returns['return_20d'] = df_returns[price_col].pct_change(20)

        return df_returns

    def calculate_volatility(self, df: pd.DataFrame, return_col: str = 'daily_return', 
                           window: int = 20) -> pd.DataFrame:
        """
        计算波动率

        Parameters
        ----------
        df : pd.DataFrame
            数据
        return_col : str
            收益率列名
        window : int
            滚动窗口大小

        Returns
        -------
        pd.DataFrame
            包含波动率的数据
        """
        if df.empty or return_col not in df.columns:
            return df

        df_vol = df.copy()

        # 滚动波动率（年化）
        df_vol[f'volatility_{window}d'] = df_vol[return_col].rolling(window=window).std() * np.sqrt(252)

        # 历史波动率
        df_vol['historical_volatility'] = df_vol[return_col].std() * np.sqrt(252)

        # 已实现波动率
        df_vol['realized_volatility'] = np.sqrt(252) * np.sqrt((df_vol[return_col] ** 2).rolling(window=window).mean())

        return df_vol

    def calculate_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算成交量指标

        Parameters
        ----------
        df : pd.DataFrame
            数据

        Returns
        -------
        pd.DataFrame
            包含成交量指标的数据
        """
        if df.empty or 'volume' not in df.columns:
            return df

        df_volume = df.copy()

        # 成交量移动平均
        df_volume['volume_ma5'] = df_volume['volume'].rolling(window=5).mean()
        df_volume['volume_ma20'] = df_volume['volume'].rolling(window=20).mean()

        # 成交量比率
        df_volume['volume_ratio'] = df_volume['volume'] / df_volume['volume_ma20']

        # 资金流向
        if all(col in df_volume.columns for col in ['close', 'high', 'low', 'volume']):
            typical_price = (df_volume['high'] + df_volume['low'] + df_volume['close']) / 3
            df_volume['money_flow'] = typical_price * df_volume['volume']

        # 成交量价格趋势
        if 'close' in df_volume.columns:
            df_volume['vpt'] = df_volume['volume'] * ((df_volume['close'] - df_volume['close'].shift(1)) / 
                                                    df_volume['close'].shift(1))
            df_volume['vpt'] = df_volume['vpt'].cumsum()

        return df_volume

    def calculate_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算价格特征

        Parameters
        ----------
        df : pd.DataFrame
            数据

        Returns
        -------
        pd.DataFrame
            包含价格特征的数据
        """
        if df.empty:
            return df

        df_features = df.copy()

        # 价格移动平均
        if 'close' in df_features.columns:
            df_features['ma5'] = df_features['close'].rolling(window=5).mean()
            df_features['ma10'] = df_features['close'].rolling(window=10).mean()
            df_features['ma20'] = df_features['close'].rolling(window=20).mean()
            df_features['ma60'] = df_features['close'].rolling(window=60).mean()
            df_features['ma120'] = df_features['close'].rolling(window=120).mean()

            # 移动平均交叉
            df_features['ma_cross_5_20'] = df_features['ma5'] - df_features['ma20']
            df_features['ma_cross_10_60'] = df_features['ma10'] - df_features['ma60']

        # 价格动量
        if 'close' in df_features.columns:
            df_features['momentum_5'] = df_features['close'] - df_features['close'].shift(5)
            df_features['momentum_10'] = df_features['close'] - df_features['close'].shift(10)
            df_features['momentum_20'] = df_features['close'] - df_features['close'].shift(20)

            # 价格变化率
            df_features['roc_5'] = df_features['close'].pct_change(5)
            df_features['roc_10'] = df_features['close'].pct_change(10)
            df_features['roc_20'] = df_features['close'].pct_change(20)

        # 价格区间特征
        if all(col in df_features.columns for col in ['high', 'low', 'close']):
            # 真实波幅
            df_features['tr'] = pd.concat([
                df_features['high'] - df_features['low'],
                (df_features['high'] - df_features['close'].shift(1)).abs(),
                (df_features['low'] - df_features['close'].shift(1)).abs()
            ], axis=1).max(axis=1)

            # 平均真实波幅
            df_features['atr_14'] = df_features['tr'].rolling(window=14).mean()

            # 价格位置
            df_features['price_position'] = (df_features['close'] - df_features['low']) / \
                                          (df_features['high'] - df_features['low'] + 1e-10)

        # 价格形态特征
        if all(col in df_features.columns for col in ['open', 'high', 'low', 'close']):
            # 实体大小
            df_features['body_size'] = (df_features['close'] - df_features['open']).abs()
            df_features['body_ratio'] = df_features['body_size'] / \
                                       (df_features['high'] - df_features['low'] + 1e-10)

            # 上下影线
            df_features['upper_shadow'] = df_features['high'] - df_features[['open', 'close']].max(axis=1)
            df_features['lower_shadow'] = df_features[['open', 'close']].min(axis=1) - df_features['low']

        return df_features

    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算技术指标

        Parameters
        ----------
        df : pd.DataFrame
            数据

        Returns
        -------
        pd.DataFrame
            包含技术指标的数据
        """
        if df.empty:
            return df

        df_tech = df.copy()

        # RSI (相对强弱指数)
        if 'close' in df_tech.columns:
            delta = df_tech['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / (loss + 1e-10)
            df_tech['rsi_14'] = 100 - (100 / (1 + rs))

        # MACD (移动平均收敛发散)
        if 'close' in df_tech.columns:
            exp1 = df_tech['close'].ewm(span=12, adjust=False).mean()
            exp2 = df_tech['close'].ewm(span=26, adjust=False).mean()
            df_tech['macd'] = exp1 - exp2
            df_tech['macd_signal'] = df_tech['macd'].ewm(span=9, adjust=False).mean()
            df_tech['macd_hist'] = df_tech['macd'] - df_tech['macd_signal']

        # 布林带
        if 'close' in df_tech.columns:
            df_tech['bb_middle'] = df_tech['close'].rolling(window=20).mean()
            bb_std = df_tech['close'].rolling(window=20).std()
            df_tech['bb_upper'] = df_tech['bb_middle'] + 2 * bb_std
            df_tech['bb_lower'] = df_tech['bb_middle'] - 2 * bb_std
            df_tech['bb_width'] = df_tech['bb_upper'] - df_tech['bb_lower']
            df_tech['bb_position'] = (df_tech['close'] - df_tech['bb_lower']) / \
                                   (df_tech['bb_upper'] - df_tech['bb_lower'] + 1e-10)

        # 随机指标
        if all(col in df_tech.columns for col in ['high', 'low', 'close']):
            low_14 = df_tech['low'].rolling(window=14).min()
            high_14 = df_tech['high'].rolling(window=14).max()
            df_tech['stoch_k'] = 100 * (df_tech['close'] - low_14) / (high_14 - low_14 + 1e-10)
            df_tech['stoch_d'] = df_tech['stoch_k'].rolling(window=3).mean()

        # CCI (商品通道指数)
        if all(col in df_tech.columns for col in ['high', 'low', 'close']):
            tp = (df_tech['high'] + df_tech['low'] + df_tech['close']) / 3
            sma_tp = tp.rolling(window=20).mean()
            mad_tp = (tp - sma_tp).abs().rolling(window=20).mean()
            df_tech['cci'] = (tp - sma_tp) / (0.015 * mad_tp + 1e-10)

        return df_tech

    def calculate_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算统计特征

        Parameters
        ----------
        df : pd.DataFrame
            数据

        Returns
        -------
        pd.DataFrame
            包含统计特征的数据
        """
        if df.empty:
            return df

        df_stats = df.copy()

        # 偏度和峰度
        if 'close' in df_stats.columns:
            returns = df_stats['close'].pct_change().dropna()
            if len(returns) > 0:
                df_stats['skewness_20'] = returns.rolling(window=20).skew()
                df_stats['kurtosis_20'] = returns.rolling(window=20).kurt()

        # 自相关系数
        if 'close' in df_stats.columns:
            returns = df_stats['close'].pct_change().dropna()
            if len(returns) > 10:
                df_stats['autocorr_1'] = returns.rolling(window=20).apply(
                    lambda x: x.autocorr(lag=1), raw=False
                )
                df_stats['autocorr_5'] = returns.rolling(window=20).apply(
                    lambda x: x.autocorr(lag=5), raw=False
                )

        # 波动率聚集特征
        if 'daily_return' in df_stats.columns:
            squared_returns = df_stats['daily_return'] ** 2
            df_stats['vol_clustering'] = squared_returns.rolling(window=20).mean()

        # 分位数特征
        if 'close' in df_stats.columns:
            df_stats['price_quantile_25'] = df_stats['close'].rolling(window=20).quantile(0.25)
            df_stats['price_quantile_50'] = df_stats['close'].rolling(window=20).quantile(0.50)
            df_stats['price_quantile_75'] = df_stats['close'].rolling(window=20).quantile(0.75)

        return df_stats

    def process_pipeline(self, df: pd.DataFrame, 
                        steps: List[str] = None) -> pd.DataFrame:
        """
        数据处理流水线

        Parameters
        ----------
        df : pd.DataFrame
            原始数据
        steps : List[str]
            处理步骤列表，可选步骤：
            'clean', 'returns', 'volatility', 'volume', 
            'price_features', 'technical', 'statistical'

        Returns
        -------
        pd.DataFrame
            处理后的数据
        """
        if df.empty:
            return df

        if steps is None:
            steps = ['clean', 'returns', 'volatility', 'volume', 
                    'price_features', 'technical', 'statistical']

        processed_df = df.copy()

        for step in steps:
            logger.info(f"执行处理步骤: {step}")

            if step == 'clean':
                processed_df = self.clean_data(processed_df)
            elif step == 'returns':
                processed_df = self.calculate_returns(processed_df)
            elif step == 'volatility':
                processed_df = self.calculate_volatility(processed_df)
            elif step == 'volume':
                processed_df = self.calculate_volume_indicators(processed_df)
            elif step == 'price_features':
                processed_df = self.calculate_price_features(processed_df)
            elif step == 'technical':
                processed_df = self.calculate_technical_indicators(processed_df)
            elif step == 'statistical':
                processed_df = self.calculate_statistical_features(processed_df)
            else:
                logger.warning(f"未知处理步骤: {step}")

        # 删除处理过程中产生的NaN值
        processed_df = processed_df.dropna()

        logger.info(f"数据处理完成，最终数据形状: {processed_df.shape}")
        return processed_df

    def prepare_features_for_model(self, df: pd.DataFrame, 
                                 target_col: str = 'daily_return',
                                 lookahead: int = 1) -> Tuple[pd.DataFrame, pd.Series]:
        """
        准备机器学习特征

        Parameters
        ----------
        df : pd.DataFrame
            处理后的数据
        target_col : str
            目标列名
        lookahead : int
            预测未来多少期

        Returns
        -------
        Tuple[pd.DataFrame, pd.Series]
            特征数据和目标变量
        """
        if df.empty or target_col not in df.columns:
            return pd.DataFrame(), pd.Series()

        # 创建特征数据
        feature_cols = [col for col in df.columns if col != target_col]
        X = df[feature_cols].copy()

        # 创建目标变量（未来收益率）
        y = df[target_col].shift(-lookahead)

        # 删除NaN值
        valid_idx = X.index.intersection(y.dropna().index)
        X = X.loc[valid_idx]
        y = y.loc[valid_idx]

        logger.info(f"特征准备完成，X形状: {X.shape}, y形状: {y.shape}")
        return X, y


def main():
    """测试数据处理器"""
    # 创建示例数据
    dates = pd.date_range('2023-01-01', '2023-06-30', freq='D')
    np.random.seed(42)
    
    df = pd.DataFrame({
        'open': np.random.randn(len(dates)) * 10 + 100,
        'high': np.random.randn(len(dates)) * 10 + 105,
        'low': np.random.randn(len(dates)) * 10 + 95,
        'close': np.random.randn(len(dates)) * 10 + 102,
        'volume': np.random.randint(1000000, 10000000, len(dates)),
        'amount': np.random.randn(len(dates)) * 10000000 + 50000000
    }, index=dates)

    print(f"原始数据形状: {df.shape}")
    print(df.head())

    # 初始化处理器
    processor = DataProcessor()

    # 执行处理流水线
    processed_df = processor.process_pipeline(
        df,
        steps=['clean', 'returns', 'volume', 'price_features', 'technical']
    )

    print(f"\n处理后的数据形状: {processed_df.shape}")
    print("处理后的列:", list(processed_df.columns))
    print(processed_df[['close', 'daily_return', 'ma5', 'ma20', 'rsi_14']].head())

    # 准备机器学习特征
    X, y = processor.prepare_features_for_model(processed_df)
    print(f"\n机器学习特征 - X形状: {X.shape}, y形状: {y.shape}")
    print("特征列示例:", X.columns.tolist()[:10])


if __name__ == '__main__':
    main()