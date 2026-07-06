#!/usr/bin/env python3
"""
机器学习交易策略
包含基于LSTM的时间序列预测和基于随机森林的分类策略
"""

from typing import Dict, Any, List, Tuple, Optional
import pandas as pd
import numpy as np
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

from .base import BaseStrategy
from .indicators import TechnicalIndicators


class FeatureEngineer:
    """
    特征工程类
    负责从原始价格数据中提取机器学习特征
    """
    
    @staticmethod
    def create_price_features(df: pd.DataFrame, price_col: str = 'close') -> pd.DataFrame:
        """
        创建价格相关特征
        
        Parameters
        ----------
        df : pd.DataFrame
            原始数据
        price_col : str
            价格列名
            
        Returns
        -------
        pd.DataFrame
            包含价格特征的DataFrame
        """
        if price_col not in df.columns:
            raise ValueError(f"价格列 '{price_col}' 不存在")
        
        features = pd.DataFrame(index=df.index)
        prices = df[price_col]
        
        # 基本价格特征
        features['price'] = prices
        features['price_change'] = prices.pct_change()
        features['log_return'] = np.log(prices / prices.shift(1))
        
        # 移动平均特征
        for window in [5, 10, 20, 30, 60]:
            features[f'ma_{window}'] = prices.rolling(window=window).mean()
            features[f'ma_ratio_{window}'] = prices / features[f'ma_{window}']
            features[f'ma_diff_{window}'] = prices - features[f'ma_{window}']
        
        # 价格波动特征
        features['price_std_5'] = prices.rolling(window=5).std()
        features['price_std_10'] = prices.rolling(window=10).std()
        features['price_std_20'] = prices.rolling(window=20).std()
        
        # 价格极值特征
        features['price_max_5'] = prices.rolling(window=5).max()
        features['price_min_5'] = prices.rolling(window=5).min()
        features['price_range_5'] = features['price_max_5'] - features['price_min_5']
        
        features['price_max_10'] = prices.rolling(window=10).max()
        features['price_min_10'] = prices.rolling(window=10).min()
        features['price_range_10'] = features['price_max_10'] - features['price_min_10']
        
        # 动量特征
        for period in [1, 3, 5, 10, 20]:
            features[f'momentum_{period}'] = prices.pct_change(periods=period)
        
        # 加速度特征（动量的变化率）
        features['acceleration_5'] = features['momentum_5'].diff()
        features['acceleration_10'] = features['momentum_10'].diff()
        
        return features
    
    @staticmethod
    def create_volume_features(df: pd.DataFrame, volume_col: str = 'volume') -> pd.DataFrame:
        """
        创建成交量相关特征
        
        Parameters
        ----------
        df : pd.DataFrame
            原始数据
        volume_col : str
            成交量列名
            
        Returns
        -------
        pd.DataFrame
            包含成交量特征的DataFrame
        """
        if volume_col not in df.columns:
            logger.warning(f"成交量列 '{volume_col}' 不存在，跳过成交量特征")
            return pd.DataFrame(index=df.index)
        
        features = pd.DataFrame(index=df.index)
        volume = df[volume_col]
        
        # 基本成交量特征
        features['volume'] = volume
        features['volume_change'] = volume.pct_change()
        features['volume_log'] = np.log(volume + 1)  # 加1避免log(0)
        
        # 移动平均成交量
        for window in [5, 10, 20]:
            features[f'volume_ma_{window}'] = volume.rolling(window=window).mean()
            features[f'volume_ratio_{window}'] = volume / features[f'volume_ma_{window}']
        
        # 成交量波动特征
        features['volume_std_5'] = volume.rolling(window=5).std()
        features['volume_std_10'] = volume.rolling(window=10).std()
        
        # 成交量与价格关系
        if 'close' in df.columns:
            price = df['close']
            features['price_volume_corr_5'] = price.rolling(window=5).corr(volume)
            features['price_volume_corr_10'] = price.rolling(window=10).corr(volume)
            
            # 量价背离特征
            features['price_up_volume_down'] = ((price.pct_change() > 0) & (volume.pct_change() < 0)).astype(int)
            features['price_down_volume_up'] = ((price.pct_change() < 0) & (volume.pct_change() > 0)).astype(int)
        
        return features
    
    @staticmethod
    def create_technical_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        创建技术指标特征
        
        Parameters
        ----------
        df : pd.DataFrame
            原始数据
            
        Returns
        -------
        pd.DataFrame
            包含技术指标特征的DataFrame
        """
        features = pd.DataFrame(index=df.index)
        
        try:
            # 使用现有的TechnicalIndicators类计算指标
            if 'close' in df.columns:
                # RSI特征
                features['rsi_14'] = TechnicalIndicators.rsi(df, 'close', 14)
                features['rsi_7'] = TechnicalIndicators.rsi(df, 'close', 7)
                features['rsi_diff'] = features['rsi_14'] - features['rsi_7']
                
                # MACD特征
                macd_line, signal_line, histogram = TechnicalIndicators.macd(df, 'close')
                features['macd'] = macd_line
                features['macd_signal'] = signal_line
                features['macd_hist'] = histogram
                features['macd_cross'] = (macd_line > signal_line).astype(int)
                
                # 布林带特征
                bb_upper, bb_middle, bb_lower = TechnicalIndicators.bollinger_bands(df, 'close')
                features['bb_upper'] = bb_upper
                features['bb_middle'] = bb_middle
                features['bb_lower'] = bb_lower
                features['bb_position'] = (df['close'] - bb_lower) / (bb_upper - bb_lower + 1e-10)
                features['bb_width'] = bb_upper - bb_lower
                
                # 移动平均线特征
                features['ma5'] = TechnicalIndicators.moving_average(df, 'close', 5, 'sma')
                features['ma10'] = TechnicalIndicators.moving_average(df, 'close', 10, 'sma')
                features['ma20'] = TechnicalIndicators.moving_average(df, 'close', 20, 'sma')
                features['ma_cross_5_10'] = (features['ma5'] > features['ma10']).astype(int)
                features['ma_cross_10_20'] = (features['ma10'] > features['ma20']).astype(int)
            
            # 如果有高低价数据，计算更多指标
            if all(col in df.columns for col in ['high', 'low', 'close']):
                # 随机指标
                stoch_k, stoch_d = TechnicalIndicators.stochastic_oscillator(df)
                features['stoch_k'] = stoch_k
                features['stoch_d'] = stoch_d
                features['stoch_cross'] = (stoch_k > stoch_d).astype(int)
                
                # ATR特征
                features['atr_14'] = TechnicalIndicators.atr(df)
                
                # CCI特征
                features['cci_20'] = TechnicalIndicators.cci(df)
                
                # 威廉指标
                features['williams_r_14'] = TechnicalIndicators.williams_r(df)
            
            # 成交量指标
            if 'volume' in df.columns and 'close' in df.columns:
                features['obv'] = TechnicalIndicators.obv(df)
                
        except Exception as e:
            logger.warning(f"计算技术指标特征失败: {e}")
        
        return features
    
    @staticmethod
    def create_all_features(df: pd.DataFrame, target_horizon: int = 1) -> Tuple[pd.DataFrame, pd.Series]:
        """
        创建所有特征并生成目标变量
        
        Parameters
        ----------
        df : pd.DataFrame
            原始数据
        target_horizon : int
            预测 horizon（未来多少期的收益率）
            
        Returns
        -------
        Tuple[pd.DataFrame, pd.Series]
            特征矩阵和目标变量
        """
        # 创建各种特征
        price_features = FeatureEngineer.create_price_features(df)
        volume_features = FeatureEngineer.create_volume_features(df)
        tech_features = FeatureEngineer.create_technical_features(df)
        
        # 合并所有特征
        all_features = pd.concat([price_features, volume_features, tech_features], axis=1)
        
        # 生成目标变量：未来N期的收益率
        if 'close' in df.columns:
            future_returns = df['close'].pct_change(target_horizon).shift(-target_horizon)
            # 将收益率转换为分类标签：1表示上涨，0表示下跌
            target = (future_returns > 0).astype(int)
        else:
            target = pd.Series(index=df.index, dtype=int)
        
        # 删除NaN值
        valid_mask = all_features.notna().all(axis=1) & target.notna()
        all_features = all_features[valid_mask]
        target = target[valid_mask]
        
        logger.info(f"创建了 {len(all_features.columns)} 个特征，{len(all_features)} 个有效样本")
        
        return all_features, target
    
    @staticmethod
    def create_sequential_features(df: pd.DataFrame, seq_length: int = 20) -> np.ndarray:
        """
        创建序列特征（用于LSTM等序列模型）
        
        Parameters
        ----------
        df : pd.DataFrame
            原始数据
        seq_length : int
            序列长度
            
        Returns
        -------
        np.ndarray
            形状为 (n_samples, seq_length, n_features) 的序列数据
        """
        # 首先创建所有特征
        all_features, _ = FeatureEngineer.create_all_features(df)
        
        if len(all_features) < seq_length:
            logger.warning(f"数据长度 {len(all_features)} 小于序列长度 {seq_length}")
            return np.array([])
        
        # 创建序列
        sequences = []
        for i in range(len(all_features) - seq_length):
            seq = all_features.iloc[i:i+seq_length].values
            sequences.append(seq)
        
        return np.array(sequences)


class LSTMStrategy(BaseStrategy):
    """
    基于LSTM的时间序列预测策略
    
    使用LSTM模型预测未来价格走势，基于预测结果生成交易信号
    """
    
    def __init__(self, seq_length: int = 20, hidden_units: int = 50, 
                 lookback_days: int = 100, prediction_horizon: int = 5,
                 confidence_threshold: float = 0.6, **kwargs):
        """
        初始化LSTM策略
        
        Parameters
        ----------
        seq_length : int
            序列长度（时间步长）
        hidden_units : int
            LSTM隐藏层单元数
        lookback_days : int
            用于训练模型的历史数据天数
        prediction_horizon : int
            预测 horizon（未来多少天）
        confidence_threshold : float
            置信度阈值，只有预测置信度超过该值才生成交易信号
        """
        params = {
            'seq_length': seq_length,
            'hidden_units': hidden_units,
            'lookback_days': lookback_days,
            'prediction_horizon': prediction_horizon,
            'confidence_threshold': confidence_threshold
        }
        params.update(kwargs)
        super().__init__(name='LSTM', params=params)
        
        # LSTM模型相关
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.feature_names = None
        
    def _build_model(self, input_shape: Tuple[int, int]) -> Any:
        """
        构建LSTM模型
        
        Parameters
        ----------
        input_shape : Tuple[int, int]
            输入形状 (seq_length, n_features)
            
        Returns
        -------
        Any
            Keras模型
        """
        try:
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
            from tensorflow.keras.optimizers import Adam
            from tensorflow.keras.callbacks import EarlyStopping
            
            model = Sequential([
                LSTM(self.params['hidden_units'], return_sequences=True, 
                    input_shape=input_shape),
                BatchNormalization(),
                Dropout(0.2),
                
                LSTM(self.params['hidden_units'], return_sequences=False),
                BatchNormalization(),
                Dropout(0.2),
                
                Dense(self.params['hidden_units'] // 2, activation='relu'),
                Dropout(0.1),
                
                Dense(1, activation='sigmoid')  # 二分类：上涨/下跌
            ])
            
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='binary_crossentropy',
                metrics=['accuracy', 'AUC']
            )
            
            return model
            
        except ImportError:
            logger.warning("TensorFlow未安装，无法使用LSTM策略")
            return None
    
    def _prepare_training_data(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        准备训练数据
        
        Parameters
        ----------
        data : pd.DataFrame
            历史数据
            
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            训练数据和标签
        """
        # 创建特征和目标
        features, target = FeatureEngineer.create_all_features(
            data, self.params['prediction_horizon']
        )
        
        if len(features) == 0:
            return np.array([]), np.array([])
        
        # 创建序列数据
        seq_length = self.params['seq_length']
        X = FeatureEngineer.create_sequential_features(data, seq_length)
        
        if len(X) == 0:
            return np.array([]), np.array([])
        
        # 对齐标签（序列数据对应的未来标签）
        y = target.iloc[seq_length:].values[:len(X)]
        
        # 确保长度一致
        min_len = min(len(X), len(y))
        X = X[:min_len]
        y = y[:min_len]
        
        return X, y
    
    def train(self, data: pd.DataFrame, epochs: int = 50, batch_size: int = 32):
        """
        训练LSTM模型
        
        Parameters
        ----------
        data : pd.DataFrame
            训练数据
        epochs : int
            训练轮数
        batch_size : int
            批大小
        """
        try:
            from sklearn.preprocessing import StandardScaler
            from sklearn.model_selection import train_test_split
            
            # 准备训练数据
            X, y = self._prepare_training_data(data)
            
            if len(X) == 0 or len(y) == 0:
                logger.warning("训练数据不足，无法训练模型")
                return
            
            # 数据标准化
            n_samples, seq_length, n_features = X.shape
            X_reshaped = X.reshape(-1, n_features)
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X_reshaped)
            X_scaled = X_scaled.reshape(n_samples, seq_length, n_features)
            
            # 划分训练集和验证集
            X_train, X_val, y_train, y_val = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42, shuffle=False
            )
            
            # 构建模型
            input_shape = (seq_length, n_features)
            self.model = self._build_model(input_shape)
            
            if self.model is None:
                return
            
            # 训练模型
            early_stopping = EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=0
            )
            
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=[early_stopping],
                verbose=0
            )
            
            self.is_trained = True
            
            # 记录训练结果
            train_acc = history.history['accuracy'][-1]
            val_acc = history.history['val_accuracy'][-1]
            logger.info(f"LSTM模型训练完成: 训练准确率={train_acc:.4f}, 验证准确率={val_acc:.4f}")
            
        except Exception as e:
            logger.error(f"训练LSTM模型失败: {e}")
    
    def predict(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用训练好的模型进行预测
        
        Parameters
        ----------
        data : pd.DataFrame
            待预测数据
            
        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            预测概率和置信度
        """
        if not self.is_trained or self.model is None or self.scaler is None:
            logger.warning("模型未训练，无法进行预测")
            return np.array([]), np.array([])
        
        try:
            # 准备数据
            seq_length = self.params['seq_length']
            X_seq = FeatureEngineer.create_sequential_features(data, seq_length)
            
            if len(X_seq) == 0:
                return np.array([]), np.array([])
            
            # 标准化
            n_samples, seq_length, n_features = X_seq.shape
            X_reshaped = X_seq.reshape(-1, n_features)
            X_scaled = self.scaler.transform(X_reshaped)
            X_scaled = X_scaled.reshape(n_samples, seq_length, n_features)
            
            # 预测
            predictions = self.model.predict(X_scaled, verbose=0)
            predictions = predictions.flatten()
            
            # 计算置信度（预测概率与0.5的距离）
            confidence = np.abs(predictions - 0.5) * 2  # 映射到[0, 1]
            
            return predictions, confidence
            
        except Exception as e:
            logger.error(f"预测失败: {e}")
            return np.array([]), np.array([])
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        生成LSTM策略信号
        
        Parameters
        ----------
        data : pd.DataFrame
            输入数据
            
        Returns
        -------
        pd.DataFrame
            交易信号
        """
        # 如果没有训练，先使用历史数据训练模型
        if not self.is_trained:
            lookback_days = self.params['lookback_days']
            if len(data) > lookback_days:
                train_data = data.iloc[-lookback_days:]
                self.train(train_data)
            else:
                logger.warning("数据不足，无法训练模型")
                return pd.DataFrame(index=data.index, columns=['signal'])
        
        # 进行预测
        predictions, confidence = self.predict(data)
        
        if len(predictions) == 0:
            return pd.DataFrame(index=data.index, columns=['signal'])
        
        # 生成信号
        signals = pd.DataFrame(index=data.index, columns=['signal'])
        signals['signal'] = 0
        
        # 获取最近的预测结果
        threshold = self.params['confidence_threshold']
        
        # 由于序列数据，预测结果对应的是未来的时间点
        # 这里简化处理，将最后一个预测结果应用于当前
        if len(predictions) > 0:
            last_pred = predictions[-1]
            last_conf = confidence[-1] if len(confidence) > 0 else 0
            
            # 只有当置信度足够高时才生成信号
            if last_conf >= threshold:
                if last_pred > 0.5:  # 预测上涨
                    signals.iloc[-1, 0] = 1
                else:  # 预测下跌
                    signals.iloc[-1, 0] = -1
        
        # 记录信号
        self.signal_history.append({
            'date': data.index[-1] if len(data) > 0 else None,
            'signal': signals['signal'].iloc[-1] if len(signals) > 0 else 0,
            'prediction': last_pred if 'last_pred' in locals() else 0,
            'confidence': last_conf if 'last_conf' in locals() else 0
        })
        
        logger.info(f"LSTM策略生成信号: 信号={signals['signal'].iloc[-1]}, "
                   f"置信度={last_conf:.2f}, 预测={last_pred:.2f}")
        
        return signals


class RandomForestStrategy(BaseStrategy):
    """
    基于随机森林的分类策略
    
    使用随机森林模型预测未来价格涨跌，基于预测结果生成交易信号
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 10,
                 lookback_days: int = 200, prediction_horizon: int = 3,
                 feature_importance_threshold: float = 0.01, **kwargs):
        """
        初始化随机森林策略
        
        Parameters
        ----------
        n_estimators : int
            随机森林中树的数量
        max_depth : int
            树的最大深度
        lookback_days : int
            用于训练模型的历史数据天数
        prediction_horizon : int
            预测 horizon（未来多少天）
        feature_importance_threshold : float
            特征重要性阈值，用于特征选择
        """
        params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'lookback_days': lookback_days,
            'prediction_horizon': prediction_horizon,
            'feature_importance_threshold': feature_importance_threshold
        }
        params.update(kwargs)
        super().__init__(name='RandomForest', params=params)
        
        # 随机森林模型相关
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.feature_importances = None
        self.selected_features = None
        
    def _build_model(self) -> Any:
        """
        构建随机森林模型
        
        Returns
        -------
        Any
            随机森林模型
        """
        try:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.metrics import accuracy_score
            
            model = RandomForestClassifier(
                n_estimators=self.params['n_estimators'],
                max_depth=self.params['max_depth'],
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                bootstrap=True,
                n_jobs=-1,  # 使用所有CPU核心
                random_state=42,
                verbose=0
            )
            
            return model
            
        except ImportError:
            logger.warning("scikit-learn未安装，无法使用随机森林策略")
            return None
    
    def _prepare_training_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        准备训练数据
        
        Parameters
        ----------
        data : pd.DataFrame
            历史数据
            
        Returns
        -------
        Tuple[pd.DataFrame, pd.Series]
            训练特征和标签
        """
        # 创建特征和目标
        features, target = FeatureEngineer.create_all_features(
            data, self.params['prediction_horizon']
        )
        
        return features, target
    
    def _select_features(self, X: pd.DataFrame, y: pd.Series) -> List[str]:
        """
        基于特征重要性选择特征
        
        Parameters
        ----------
        X : pd.DataFrame
            特征矩阵
        y : pd.Series
            目标变量
            
        Returns
        -------
        List[str]
            选中的特征名列表
        """
        if self.model is None:
            return X.columns.tolist()
        
        # 训练模型获取特征重要性
        self.model.fit(X, y)
        importances = self.model.feature_importances_
        self.feature_importances = pd.Series(importances, index=X.columns)
        
        # 根据阈值选择特征
        threshold = self.params['feature_importance_threshold']
        selected = self.feature_importances[
            self.feature_importances >= threshold
        ].index.tolist()
        
        if len(selected) == 0:
            # 如果没有特征超过阈值，选择重要性最高的10个特征
            selected = self.feature_importances.nlargest(10).index.tolist()
        
        logger.info(f"从 {len(X.columns)} 个特征中选择了 {len(selected)} 个重要特征")
        
        return selected
    
    def train(self, data: pd.DataFrame):
        """
        训练随机森林模型
        
        Parameters
        ----------
        data : pd.DataFrame
            训练数据
        """
        try:
            from sklearn.preprocessing import StandardScaler
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import accuracy_score, classification_report
            
            # 准备训练数据
            X, y = self._prepare_training_data(data)
            
            if len(X) == 0 or len(y) == 0:
                logger.warning("训练数据不足，无法训练模型")
                return
            
            # 删除NaN值
            mask = X.notna().all(axis=1) & y.notna()
            X = X[mask]
            y = y[mask]
            
            if len(X) < 100:  # 至少需要100个样本
                logger.warning(f"有效样本数 {len(X)} 不足，无法训练模型")
                return
            
            # 构建模型
            self.model = self._build_model()
            
            if self.model is None:
                return
            
            # 特征选择
            self.selected_features = self._select_features(X, y)
            X_selected = X[self.selected_features]
            
            # 数据标准化
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X_selected)
            
            # 划分训练集和测试集
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42, shuffle=False
            )
            
            # 训练模型
            self.model.fit(X_train, y_train)
            self.is_trained = True
            
            # 评估模型
            y_pred = self.model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            logger.info(f"随机森林模型训练完成: 测试准确率={accuracy:.4f}")
            
            # 记录特征重要性
            if self.feature_importances is not None:
                top_features = self.feature_importances.nlargest(5)
                logger.info(f"Top 5重要特征: {top_features.to_dict()}")
            
        except Exception as e:
            logger.error(f"训练随机森林模型失败: {e}")
    
    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        """
        使用训练好的模型进行概率预测
        
        Parameters
        ----------
        data : pd.DataFrame
            待预测数据
            
        Returns
        -------
        np.ndarray
            预测概率（上涨的概率）
        """
        if not self.is_trained or self.model is None or self.scaler is None:
            logger.warning("模型未训练，无法进行预测")
            return np.array([])
        
        try:
            # 创建特征
            features, _ = FeatureEngineer.create_all_features(
                data, self.params['prediction_horizon']
            )
            
            if len(features) == 0:
                return np.array([])
            
            # 选择特征
            if self.selected_features is not None:
                # 确保所有选中的特征都存在
                available_features = [f for f in self.selected_features if f in features.columns]
                if len(available_features) == 0:
                    return np.array([])
                features_selected = features[available_features]
            else:
                features_selected = features
            
            # 标准化
            X_scaled = self.scaler.transform(features_selected)
            
            # 预测概率
            proba = self.model.predict_proba(X_scaled)
            
            # 返回上涨的概率（第二列）
            if proba.shape[1] == 2:
                return proba[:, 1]  # 上涨的概率
            else:
                return proba[:, 0]
            
        except Exception as e:
            logger.error(f"预测失败: {e}")
            return np.array([])
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        生成随机森林策略信号
        
        Parameters
        ----------
        data : pd.DataFrame
            输入数据
            
        Returns
        -------
        pd.DataFrame
            交易信号
        """
        # 如果没有训练，先使用历史数据训练模型
        if not self.is_trained:
            lookback_days = self.params['lookback_days']
            if len(data) > lookback_days:
                train_data = data.iloc[-lookback_days:]
                self.train(train_data)
            else:
                logger.warning("数据不足，无法训练模型")
                return pd.DataFrame(index=data.index, columns=['signal'])
        
        # 进行预测
        probabilities = self.predict_proba(data)
        
        if len(probabilities) == 0:
            return pd.DataFrame(index=data.index, columns=['signal'])
        
        # 生成信号
        signals = pd.DataFrame(index=data.index, columns=['signal'])
        signals['signal'] = 0
        
        # 使用最新数据生成信号
        if len(probabilities) > 0:
            last_prob = probabilities[-1]
            
            # 基于概率生成信号
            if last_prob > 0.6:  # 上涨概率高，买入
                signals.iloc[-1, 0] = 1
            elif last_prob < 0.4:  # 下跌概率高，卖出
                signals.iloc[-1, 0] = -1
            # 0.4-0.6之间为持有
        
        # 记录信号
        self.signal_history.append({
            'date': data.index[-1] if len(data) > 0 else None,
            'signal': signals['signal'].iloc[-1] if len(signals) > 0 else 0,
            'probability': last_prob if 'last_prob' in locals() else 0.5,
            'confidence': abs(last_prob - 0.5) * 2 if 'last_prob' in locals() else 0
        })
        
        logger.info(f"随机森林策略生成信号: 信号={signals['signal'].iloc[-1]}, "
                   f"上涨概率={last_prob:.2f}")
        
        return signals


# 策略工厂函数
def create_ml_strategy(strategy_name: str, **params) -> BaseStrategy:
    """
    根据策略名称创建机器学习策略实例
    
    Parameters
    ----------
    strategy_name : str
        策略名称，可选值: 'lstm', 'random_forest'
    **params : dict
        策略参数
    
    Returns
    -------
    BaseStrategy
        策略实例
    """
    strategies = {
        'lstm': LSTMStrategy,
        'random_forest': RandomForestStrategy
    }
    
    if strategy_name not in strategies:
        raise ValueError(f"未知的机器学习策略名称: {strategy_name}。可用策略: {list(strategies.keys())}")
    
    return strategies[strategy_name](**params)


# 测试函数
def main():
    """测试机器学习策略"""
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
    
    print(f"测试数据形状: {df.shape}")
    
    # 测试特征工程
    print("\n=== 测试特征工程 ===")
    features, target = FeatureEngineer.create_all_features(df)
    print(f"特征矩阵形状: {features.shape}")
    print(f"目标变量形状: {target.shape}")
    print(f"特征列: {list(features.columns)[:10]}...")  # 显示前10个特征
    
    # 测试随机森林策略
    print("\n=== 测试随机森林策略 ===")
    rf_strategy = RandomForestStrategy(
        n_estimators=50,  # 测试时使用较小的树
        max_depth=5,
        lookback_days=100,
        prediction_horizon=3
    )
    
    # 训练模型
    rf_strategy.train(df)
    
    if rf_strategy.is_trained:
        # 生成信号
        signals = rf_strategy.generate_signals(df)
        print(f"生成的信号: {signals['signal'].value_counts().to_dict()}")
        
        # 运行回测
        results = rf_strategy.backtest(df, initial_cash=100000)
        
        if results:
            print(f"\n回测结果:")
            print(f"总收益: {results['total_return']:.2%}")
            print(f"年化收益: {results['annual_return']:.2%}")
            print(f"夏普比率: {results['sharpe_ratio']:.2f}")
            print(f"最大回撤: {results['max_drawdown']:.2%}")
            print(f"交易次数: {results['total_trades']}")
    
    # 测试LSTM策略（如果TensorFlow可用）
    print("\n=== 测试LSTM策略 ===")
    try:
        import tensorflow as tf
        print("TensorFlow可用，测试LSTM策略")
        
        lstm_strategy = LSTMStrategy(
            seq_length=10,
            hidden_units=20,  # 测试时使用较小的网络
            lookback_days=100,
            prediction_horizon=3,
            confidence_threshold=0.3  # 测试时降低阈值
        )
        
        # 生成信号（会自动训练模型）
        signals = lstm_strategy.generate_signals(df)
        print(f"LSTM生成的信号: {signals['signal'].value_counts().to_dict()}")
        
    except ImportError:
        print("TensorFlow不可用，跳过LSTM策略测试")
    
    print("\n机器学习策略测试完成！")


if __name__ == '__main__':
    main()