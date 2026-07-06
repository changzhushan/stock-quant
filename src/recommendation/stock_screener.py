#!/usr/bin/env python3
"""
股票筛选器

根据多种标准筛选出符合条件的股票
包括流动性、技术指标、基本面等
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from loguru import logger
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 导入项目模块
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.fetcher import StockDataFetcher
from src.data.processor import DataProcessor
from src.strategy.indicators import TechnicalIndicators
from src.strategy.ml_strategies import RandomForestStrategy


class StockScreener:
    """股票筛选器"""
    
    def __init__(self, 
                 data_source: str = 'akshare',
                 enable_cache: bool = True,
                 lookback_days: int = 60):
        """
        初始化股票筛选器
        
        Parameters
        ----------
        data_source : str
            数据源
        enable_cache : bool
            是否启用缓存
        lookback_days : int
            回看天数，用于计算技术指标
        """
        self.fetcher = StockDataFetcher(source=data_source, enable_cache=enable_cache)
        self.processor = DataProcessor()
        self.indicators = TechnicalIndicators()
        self.lookback_days = lookback_days
        
        # 初始化机器学习策略（用于预测评分）
        self.ml_strategy = RandomForestStrategy(
            n_estimators=100,
            max_depth=10,
            lookback_days=200,
            prediction_horizon=3
        )
        self.ml_model_trained = False
        
    def get_eligible_stocks(self, 
                           market: str = 'A',
                           min_price: float = 5.0,
                           max_price: float = 200.0,
                           min_volume: float = 1000000,
                           min_market_cap: float = 1e9) -> List[str]:
        """
        获取符合条件的股票列表（初步筛选）
        
        Parameters
        ----------
        market : str
            市场类型
        min_price : float
            最低价格（元）
        max_price : float
            最高价格（元）
        min_volume : float
            最低日均成交量（股）
        min_market_cap : float
            最低市值（元）
            
        Returns
        -------
        List[str]
            符合条件的股票代码列表
        """
        try:
            # 获取股票列表
            stock_list = self.fetcher.get_stock_list(market=market)
            if stock_list.empty:
                logger.warning("未获取到股票列表")
                return []
            
            eligible_stocks = []
            total_stocks = len(stock_list)
            
            logger.info(f"开始筛选 {total_stocks} 只股票...")
            
            for idx, (_, row) in enumerate(stock_list.iterrows()):
                symbol = row['symbol']
                
                if idx % 100 == 0:
                    logger.info(f"进度: {idx}/{total_stocks}")
                
                try:
                    # 获取最近数据
                    end_date = datetime.now().strftime('%Y-%m-%d')
                    start_date = (datetime.now() - timedelta(days=self.lookback_days + 10)).strftime('%Y-%m-%d')
                    
                    data = self.fetcher.get_daily_data(
                        symbol=symbol,
                        start_date=start_date,
                        end_date=end_date,
                        adjust='qfq'
                    )
                    
                    if data.empty or len(data) < 20:  # 至少需要20个交易日的数据
                        continue
                    
                    # 计算基本统计
                    avg_price = data['close'].mean()
                    avg_volume = data['volume'].mean()
                    
                    # 价格筛选
                    if avg_price < min_price or avg_price > max_price:
                        continue
                    
                    # 成交量筛选
                    if avg_volume < min_volume:
                        continue
                    
                    # 波动性筛选（排除波动性过大的股票）
                    volatility = data['close'].pct_change().std()
                    if volatility > 0.1:  # 日波动率超过10%
                        continue
                    
                    eligible_stocks.append(symbol)
                    
                except Exception as e:
                    # 跳过有问题的股票
                    continue
            
            logger.info(f"初步筛选完成，共 {len(eligible_stocks)} 只股票符合条件")
            return eligible_stocks
            
        except Exception as e:
            logger.error(f"筛选股票失败: {e}")
            return []
    
    def screen_by_technical_indicators(self, 
                                     symbols: List[str],
                                     min_rsi: float = 30.0,
                                     max_rsi: float = 70.0,
                                     min_momentum: float = 0.0,
                                     require_uptrend: bool = True) -> Dict[str, Dict[str, Any]]:
        """
        根据技术指标筛选股票
        
        Parameters
        ----------
        symbols : List[str]
            待筛选的股票代码列表
        min_rsi : float
            RSI最低值
        max_rsi : float
            RSI最高值
        min_momentum : float
            最小动量（收益率）
        require_uptrend : bool
            是否要求处于上升趋势
            
        Returns
        -------
        Dict[str, Dict[str, Any]]
            筛选结果，键为股票代码，值为技术指标数据
        """
        results = {}
        
        logger.info(f"开始技术指标筛选 {len(symbols)} 只股票...")
        
        for idx, symbol in enumerate(symbols):
            if idx % 50 == 0:
                logger.info(f"进度: {idx}/{len(symbols)}")
            
            try:
                # 获取数据
                end_date = datetime.now().strftime('%Y-%m-%d')
                start_date = (datetime.now() - timedelta(days=self.lookback_days + 10)).strftime('%Y-%m-%d')
                
                data = self.fetcher.get_daily_data(
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    adjust='qfq'
                )
                
                if data.empty or len(data) < 30:
                    continue
                
                # 计算技术指标
                data_with_indicators = self.indicators.calculate_all_indicators(data)
                
                # 获取最新指标值
                latest = data_with_indicators.iloc[-1]
                
                # 初始化变量
                rsi = None
                ma5 = None
                ma20 = None
                
                # 检查指标条件
                if 'rsi_14' in data_with_indicators.columns:
                    rsi = latest['rsi_14']
                    if pd.isna(rsi) or rsi < min_rsi or rsi > max_rsi:
                        continue
                
                # 检查动量
                momentum_20 = data['close'].pct_change(20).iloc[-1] if len(data) >= 20 else 0
                if momentum_20 < min_momentum:
                    continue
                
                # 检查趋势（短期均线在长期均线之上）
                if require_uptrend:
                    if 'ma5' in data_with_indicators.columns and 'ma20' in data_with_indicators.columns:
                        ma5 = latest['ma5']
                        ma20 = latest['ma20']
                        if pd.isna(ma5) or pd.isna(ma20) or ma5 <= ma20:
                            continue
                    else:
                        # 如果没有均线数据但要求上升趋势，则跳过
                        continue
                
                # 计算综合得分
                score = self._calculate_technical_score(data_with_indicators)
                
                # 保存结果
                results[symbol] = {
                    'symbol': symbol,
                    'price': latest['close'] if 'close' in latest else data['close'].iloc[-1],
                    'volume': latest['volume'] if 'volume' in latest else data['volume'].iloc[-1],
                    'rsi': rsi,
                    'momentum_20': momentum_20,
                    'ma5': ma5,
                    'ma20': ma20,
                    'score': score,
                    'data': data_with_indicators
                }
                
            except Exception as e:
                # 跳过有问题的股票
                continue
        
        logger.info(f"技术指标筛选完成，共 {len(results)} 只股票符合条件")
        return results
    
    def _calculate_technical_score(self, data: pd.DataFrame) -> float:
        """
        计算技术指标综合得分
        
        Parameters
        ----------
        data : pd.DataFrame
            包含技术指标的数据
            
        Returns
        -------
        float
            综合得分（0-100）
        """
        if data.empty:
            return 0.0
        
        latest = data.iloc[-1]
        scores = []
        
        # 1. RSI得分 (30-70之间为理想，50为最佳)
        if 'rsi_14' in data.columns and not pd.isna(latest['rsi_14']):
            rsi = latest['rsi_14']
            if 40 <= rsi <= 60:
                rsi_score = 100 - abs(rsi - 50) * 2
            else:
                rsi_score = max(0, 100 - abs(rsi - 50))
            scores.append(rsi_score * 0.3)
        
        # 2. 动量得分
        if len(data) >= 20:
            momentum_20 = data['close'].pct_change(20).iloc[-1]
            momentum_score = min(100, max(0, 50 + momentum_20 * 1000))  # 每1%动量得10分
            scores.append(momentum_score * 0.3)
        
        # 3. 趋势得分
        if 'ma5' in data.columns and 'ma20' in data.columns:
            if not pd.isna(latest['ma5']) and not pd.isna(latest['ma20']):
                trend = (latest['ma5'] - latest['ma20']) / latest['ma20']
                trend_score = min(100, max(0, 50 + trend * 1000))
                scores.append(trend_score * 0.2)
        
        # 4. 波动性得分（波动性适中为佳）
        if len(data) >= 20:
            volatility = data['close'].pct_change().std()
            if volatility > 0:
                # 理想波动率在2%-5%之间
                if 0.02 <= volatility <= 0.05:
                    vol_score = 100
                else:
                    vol_score = max(0, 100 - abs(volatility - 0.035) * 2000)
                scores.append(vol_score * 0.2)
        
        # 计算加权平均分
        if scores:
            return sum(scores)
        else:
            return 0.0
    
    def screen_by_fundamentals(self, 
                              symbols: List[str],
                              max_pe: float = 50.0,
                              max_pb: float = 5.0,
                              min_roe: float = 0.08) -> Dict[str, Dict[str, Any]]:
        """
        根据基本面指标筛选股票
        
        Parameters
        ----------
        symbols : List[str]
            待筛选的股票代码列表
        max_pe : float
            最高市盈率
        max_pb : float
            最高市净率
        min_roe : float
            最低净资产收益率
            
        Returns
        -------
        Dict[str, Dict[str, Any]]
            筛选结果，键为股票代码，值为基本面数据
        """
        results = {}
        
        logger.info(f"开始基本面筛选 {len(symbols)} 只股票...")
        
        for idx, symbol in enumerate(symbols):
            if idx % 20 == 0:
                logger.info(f"进度: {idx}/{len(symbols)}")
            
            try:
                # 获取基本面信息
                basic_info = self.fetcher.get_stock_basic_info(symbol)
                
                if not basic_info:
                    continue
                
                # 提取关键指标
                pe = self._extract_float(basic_info.get('市盈率(动)', ''))
                pb = self._extract_float(basic_info.get('市净率', ''))
                roe = self._extract_float(basic_info.get('净资产收益率', ''))
                
                # 应用筛选条件
                if pe and pe > max_pe:
                    continue
                if pb and pb > max_pb:
                    continue
                if roe and roe < min_roe:
                    continue
                
                # 计算基本面得分
                score = self._calculate_fundamental_score(pe, pb, roe)
                
                # 保存结果
                results[symbol] = {
                    'symbol': symbol,
                    'pe': pe,
                    'pb': pb,
                    'roe': roe,
                    'score': score,
                    'info': basic_info
                }
                
            except Exception as e:
                # 跳过有问题的股票
                continue
        
        logger.info(f"基本面筛选完成，共 {len(results)} 只股票符合条件")
        return results
    
    def _extract_float(self, value: Any) -> Optional[float]:
        """从字符串中提取浮点数"""
        if pd.isna(value) or value is None:
            return None
        
        try:
            if isinstance(value, str):
                # 移除百分号、逗号等
                value = value.replace('%', '').replace(',', '').strip()
                if value == '' or value == '-':
                    return None
                return float(value)
            elif isinstance(value, (int, float)):
                return float(value)
            else:
                return None
        except:
            return None
    
    def _calculate_fundamental_score(self, pe: Optional[float], pb: Optional[float], roe: Optional[float]) -> float:
        """
        计算基本面综合得分
        
        Parameters
        ----------
        pe : Optional[float]
            市盈率
        pb : Optional[float]
            市净率
        roe : Optional[float]
            净资产收益率
            
        Returns
        -------
        float
            综合得分（0-100）
        """
        scores = []
        weights = []
        
        # PE得分（越低越好）
        if pe and pe > 0:
            # 理想PE在10-20之间
            if 10 <= pe <= 20:
                pe_score = 100
            else:
                pe_score = max(0, 100 - abs(pe - 15) * 2)
            scores.append(pe_score)
            weights.append(0.4)
        
        # PB得分（越低越好）
        if pb and pb > 0:
            # 理想PB在1-3之间
            if 1 <= pb <= 3:
                pb_score = 100
            else:
                pb_score = max(0, 100 - abs(pb - 2) * 20)
            scores.append(pb_score)
            weights.append(0.3)
        
        # ROE得分（越高越好）
        if roe:
            # 理想ROE > 15%
            if roe >= 0.15:
                roe_score = 100
            else:
                roe_score = min(100, roe * 500)  # 每1% ROE得5分
            scores.append(roe_score)
            weights.append(0.3)
        
        # 计算加权平均分
        if scores:
            total_weight = sum(weights)
            if total_weight > 0:
                weighted_sum = sum(s * w for s, w in zip(scores, weights))
                return weighted_sum / total_weight
        
        return 0.0
    
    def _calculate_ml_score(self, data: pd.DataFrame) -> float:
        """
        计算机器学习预测得分
        
        Parameters
        ----------
        data : pd.DataFrame
            股票历史数据
            
        Returns
        -------
        float
            机器学习预测得分（0-100）
        """
        try:
            # 如果模型未训练，尝试训练
            if not self.ml_model_trained:
                # 使用历史数据训练模型
                if len(data) >= 200:  # 需要足够的数据
                    self.ml_strategy.train(data)
                    self.ml_model_trained = self.ml_strategy.is_trained
                    logger.info("机器学习模型训练完成")
                else:
                    logger.warning("数据不足，无法训练机器学习模型")
                    return 0.0
            
            # 如果模型已训练，进行预测
            if self.ml_model_trained:
                # 获取预测概率
                probabilities = self.ml_strategy.predict_proba(data)
                
                if len(probabilities) > 0:
                    # 使用最新预测结果
                    latest_prob = probabilities[-1]
                    
                    # 将概率转换为得分（0-100）
                    # 概率>0.5表示上涨，概率越高得分越高
                    # 概率<0.5表示下跌，概率越低得分越低
                    if latest_prob >= 0.5:
                        ml_score = 50 + (latest_prob - 0.5) * 100  # 0.5->50, 1.0->100
                    else:
                        ml_score = latest_prob * 100  # 0.0->0, 0.5->50
                    
                    return ml_score
            
            return 0.0
            
        except Exception as e:
            logger.warning(f"计算机器学习得分失败: {e}")
            return 0.0
    
    def comprehensive_screening(self, 
                               market: str = 'A',
                               top_n: int = 20,
                               use_fundamentals: bool = False,
                               use_machine_learning: bool = False) -> pd.DataFrame:
        """
        综合筛选
        
        Parameters
        ----------
        market : str
            市场类型
        top_n : int
            返回前N只股票
        use_fundamentals : bool
            是否使用基本面筛选
        use_machine_learning : bool
            是否使用机器学习预测
            
        Returns
        -------
        pd.DataFrame
            筛选结果，包含股票代码、得分和各项指标
        """
        logger.info("开始综合筛选...")
        
        # 第一步：初步筛选（流动性、价格等）
        eligible_stocks = self.get_eligible_stocks(market=market)
        
        if not eligible_stocks:
            logger.warning("没有符合条件的股票")
            return pd.DataFrame()
        
        # 第二步：技术指标筛选
        technical_results = self.screen_by_technical_indicators(eligible_stocks)
        
        if not technical_results:
            logger.warning("没有通过技术指标筛选的股票")
            return pd.DataFrame()
        
        # 收集所有股票数据用于机器学习训练（如果需要）
        all_stock_data = {}
        if use_machine_learning:
            logger.info("收集股票数据用于机器学习...")
            for symbol in list(technical_results.keys())[:50]:  # 限制数量以避免内存问题
                try:
                    # 获取完整历史数据
                    end_date = datetime.now().strftime('%Y-%m-%d')
                    start_date = (datetime.now() - timedelta(days=200)).strftime('%Y-%m-%d')
                    
                    data = self.fetcher.get_daily_data(
                        symbol=symbol,
                        start_date=start_date,
                        end_date=end_date,
                        adjust='qfq'
                    )
                    
                    if not data.empty and len(data) >= 100:
                        all_stock_data[symbol] = data
                        
                except Exception as e:
                    continue
            
            # 如果有足够数据，训练模型
            if all_stock_data:
                # 合并所有数据用于训练
                training_data = []
                for symbol, data in all_stock_data.items():
                    if len(data) >= 100:
                        training_data.append(data)
                
                if training_data:
                    # 使用第一个股票的数据训练（简化实现）
                    first_symbol = list(all_stock_data.keys())[0]
                    train_data = all_stock_data[first_symbol]
                    self.ml_strategy.train(train_data)
                    self.ml_model_trained = self.ml_strategy.is_trained
                    
                    if self.ml_model_trained:
                        logger.info("机器学习模型训练完成")
        
        # 第三步：基本面筛选（可选）和机器学习评分
        fundamental_results = {}
        if use_fundamentals:
            fundamental_results = self.screen_by_fundamentals(list(technical_results.keys()))
        
        # 合并结果
        combined_results = []
        for symbol, tech_data in technical_results.items():
            # 获取技术得分
            technical_score = tech_data['score']
            
            # 获取基本面得分
            fundamental_score = 0
            if use_fundamentals and symbol in fundamental_results:
                fund_data = fundamental_results[symbol]
                fundamental_score = fund_data['score']
            
            # 获取机器学习得分
            ml_score = 0
            if use_machine_learning and self.ml_model_trained:
                if symbol in all_stock_data:
                    ml_score = self._calculate_ml_score(all_stock_data[symbol])
                elif 'data' in tech_data:  # 使用技术指标数据中的原始数据
                    ml_score = self._calculate_ml_score(tech_data['data'])
            
            # 计算综合得分
            if use_fundamentals and use_machine_learning:
                # 技术得分 * 0.4 + 基本面得分 * 0.3 + 机器学习得分 * 0.3
                combined_score = (
                    technical_score * 0.4 +
                    fundamental_score * 0.3 +
                    ml_score * 0.3
                )
            elif use_fundamentals:
                # 技术得分 * 0.6 + 基本面得分 * 0.4
                combined_score = technical_score * 0.6 + fundamental_score * 0.4
            elif use_machine_learning:
                # 技术得分 * 0.7 + 机器学习得分 * 0.3
                combined_score = technical_score * 0.7 + ml_score * 0.3
            else:
                # 仅使用技术指标
                combined_score = technical_score
            
            # 准备结果项
            result_item = {
                'symbol': symbol,
                'price': tech_data['price'],
                'volume': tech_data['volume'],
                'rsi': tech_data['rsi'],
                'momentum_20': tech_data['momentum_20'],
                'ma5': tech_data['ma5'],
                'ma20': tech_data['ma20'],
                'technical_score': technical_score,
                'combined_score': combined_score
            }
            
            # 添加基本面数据（如果可用）
            if use_fundamentals and symbol in fundamental_results:
                fund_data = fundamental_results[symbol]
                result_item.update({
                    'pe': fund_data.get('pe'),
                    'pb': fund_data.get('pb'),
                    'roe': fund_data.get('roe'),
                    'fundamental_score': fundamental_score
                })
            
            # 添加机器学习数据（如果可用）
            if use_machine_learning:
                result_item['ml_score'] = ml_score
            
            combined_results.append(result_item)
        
        # 转换为DataFrame并排序
        results_df = pd.DataFrame(combined_results)
        if not results_df.empty:
            results_df = results_df.sort_values('combined_score', ascending=False)
            results_df = results_df.head(top_n)
            results_df.reset_index(drop=True, inplace=True)
            
            logger.info(f"综合筛选完成，共筛选出 {len(results_df)} 只推荐股票")
            
            # 显示得分分布
            if use_machine_learning and 'ml_score' in results_df.columns:
                logger.info(f"机器学习得分范围: {results_df['ml_score'].min():.1f} - {results_df['ml_score'].max():.1f}")
        
        return results_df


def main():
    """测试筛选器"""
    screener = StockScreener(data_source='akshare', enable_cache=True, lookback_days=60)
    
    print("=" * 60)
    print("股票筛选器测试")
    print("=" * 60)
    
    # 测试综合筛选（传统方法）
    print("\n1. 运行综合筛选（传统方法，不使用基本面数据）...")
    results = screener.comprehensive_screening(
        market='A',
        top_n=10,
        use_fundamentals=False,
        use_machine_learning=False
    )
    
    if not results.empty:
        print(f"\n筛选出 {len(results)} 只推荐股票：")
        print(results[['symbol', 'price', 'rsi', 'momentum_20', 'technical_score', 'combined_score']].to_string())
    else:
        print("未筛选出符合条件的股票")
    
    # 测试综合筛选（机器学习增强）
    print("\n" + "=" * 60)
    print("2. 运行综合筛选（机器学习增强）...")
    print("=" * 60)
    
    try:
        ml_results = screener.comprehensive_screening(
            market='A',
            top_n=10,
            use_fundamentals=False,
            use_machine_learning=True
        )
        
        if not ml_results.empty:
            print(f"\n筛选出 {len(ml_results)} 只推荐股票（机器学习增强）：")
            
            # 显示所有可用的列
            display_cols = ['symbol', 'price', 'technical_score', 'combined_score']
            if 'ml_score' in ml_results.columns:
                display_cols.append('ml_score')
            if 'rsi' in ml_results.columns:
                display_cols.append('rsi')
            if 'momentum_20' in ml_results.columns:
                display_cols.append('momentum_20')
            
            print(ml_results[display_cols].to_string())
            
            # 比较两种方法的结果
            print("\n" + "-" * 60)
            print("方法比较:")
            print("-" * 60)
            print(f"传统方法平均得分: {results['combined_score'].mean():.1f}")
            print(f"机器学习方法平均得分: {ml_results['combined_score'].mean():.1f}")
            
            # 检查是否有共同推荐的股票
            common_symbols = set(results['symbol']).intersection(set(ml_results['symbol']))
            print(f"共同推荐的股票数量: {len(common_symbols)}")
            
            if common_symbols:
                print("共同推荐的股票:", list(common_symbols))
                
        else:
            print("未筛选出符合条件的股票（机器学习）")
            
    except Exception as e:
        print(f"机器学习筛选失败: {e}")
        print("这可能是因为缺少依赖库（如scikit-learn、tensorflow）或数据不足")


if __name__ == '__main__':
    main()