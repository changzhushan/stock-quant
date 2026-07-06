import pandas as pd
import numpy as np
import akshare as ak
import yfinance as yf
import tushare as ts
from datetime import datetime, timedelta
import time
import os
import pickle
import hashlib
from loguru import logger
from typing import Optional, Union, List, Dict, Any

# 模拟股票列表（用于演示或网络不可用时）
MOCK_STOCK_LIST = [
    {'symbol': '000001', 'name': '平安银行'},
    {'symbol': '000002', 'name': '万科A'},
    {'symbol': '000858', 'name': '五粮液'},
    {'symbol': '000333', 'name': '美的集团'},
    {'symbol': '000651', 'name': '格力电器'},
    {'symbol': '002415', 'name': '海康威视'},
    {'symbol': '600036', 'name': '招商银行'},
    {'symbol': '600519', 'name': '贵州茅台'},
    {'symbol': '601318', 'name': '中国平安'},
    {'symbol': '601888', 'name': '中国中免'},
    {'symbol': '300750', 'name': '宁德时代'},
    {'symbol': '300059', 'name': '东方财富'},
    {'symbol': '002594', 'name': '比亚迪'},
    {'symbol': '002475', 'name': '立讯精密'},
    {'symbol': '000001', 'name': '平安银行'},  # 重复，用于测试
]


def _generate_mock_stock_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    生成模拟股票数据
    
    Parameters
    ----------
    symbol : str
        股票代码
    start_date : str
        开始日期
    end_date : str
        结束日期
        
    Returns
    -------
    pd.DataFrame
        模拟股票数据
    """
    # 将日期字符串转换为datetime
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    
    # 生成交易日序列
    dates = pd.date_range(start=start_dt, end=end_dt, freq='D')
    # 移除周末
    dates = dates[dates.dayofweek < 5]
    
    if len(dates) == 0:
        dates = pd.date_range(start=start_dt, periods=30, freq='D')
    
    n_days = len(dates)
    
    # 根据股票代码生成不同的价格序列（使不同股票有不同的模式）
    seed = int(symbol) % 10000 if symbol.isdigit() else hash(symbol) % 10000
    np.random.seed(seed)
    
    # 生成价格序列
    base_price = 50 + (seed % 50)  # 基础价格在50-100之间
    trend = np.random.choice([-0.0005, 0, 0.0005])  # 日趋势
    
    price = base_price + np.cumsum(np.random.randn(n_days) * 0.5 + trend)
    
    # 生成其他价格数据
    df = pd.DataFrame({
        'open': price + np.random.randn(n_days) * 0.5,
        'high': price + np.abs(np.random.randn(n_days) * 0.8),
        'low': price - np.abs(np.random.randn(n_days) * 0.8),
        'close': price,
        'volume': np.random.randint(100000, 1000000, n_days) * (1 + seed % 10),
        'amount': np.random.randint(10000000, 100000000, n_days) * (1 + seed % 10)
    }, index=dates)
    
    df.index.name = 'date'
    return df


class StockDataFetcher:
    """股票数据获取器"""
    
    _network_failed = False  # 类变量，跟踪网络状态

    def __init__(self, source: str = 'akshare', cache_dir: str = 'data/cache', enable_cache: bool = True):
        """
        初始化数据获取器

        Parameters
        ----------
        source : str
            数据源，可选 'akshare', 'yfinance', 'tushare'
        cache_dir : str
            缓存目录
        enable_cache : bool
            是否启用缓存
        """
        self.source = source
        self.cache_dir = cache_dir
        self.enable_cache = enable_cache

        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)

        if source == 'tushare':
            ts_token = os.getenv('TUSHARE_TOKEN')
            if ts_token:
                ts.set_token(ts_token)
            else:
                logger.warning("未设置TUSHARE_TOKEN环境变量，tushare功能可能受限")

    def get_cache_key(self, symbol: str, start_date: str, end_date: str, freq: str) -> str:
        """生成缓存键"""
        key_str = f"{symbol}_{start_date}_{end_date}_{freq}_{self.source}"
        return hashlib.md5(key_str.encode()).hexdigest()

    def get_cache_path(self, cache_key: str) -> str:
        """获取缓存文件路径"""
        return os.path.join(self.cache_dir, f"{cache_key}.pkl")

    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """从缓存加载数据"""
        if not self.enable_cache:
            return None

        cache_path = self.get_cache_path(cache_key)
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'rb') as f:
                    data = pickle.load(f)
                logger.debug(f"从缓存加载数据: {cache_path}")
                return data
            except Exception as e:
                logger.warning(f"加载缓存失败: {e}")
        return None

    def _save_to_cache(self, cache_key: str, data: pd.DataFrame):
        """保存数据到缓存"""
        if not self.enable_cache:
            return

        cache_path = self.get_cache_path(cache_key)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
            logger.debug(f"数据已缓存: {cache_path}")
        except Exception as e:
            logger.warning(f"缓存数据失败: {e}")

    def get_daily_data(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = 'qfq',
        retry_count: int = 3
    ) -> pd.DataFrame:
        """
        获取日线数据

        Parameters
        ----------
        symbol : str
            股票代码，如 '000001'（akshare）, '000001.SZ'（yfinance）, '000001.SZ'（tushare）
        start_date : str
            开始日期，格式 'YYYY-MM-DD'
        end_date : str
            结束日期，格式 'YYYY-MM-DD'
        adjust : str
            复权类型，'qfq'（前复权）, 'hfq'（后复权）, 'none'（不复权）
        retry_count : int
            重试次数

        Returns
        -------
        pd.DataFrame
            日线数据，包含以下列：
            - date: 日期
            - open: 开盘价
            - high: 最高价
            - low: 最低价
            - close: 收盘价
            - volume: 成交量
            - amount: 成交额
        """
        # 如果之前网络失败，直接使用模拟数据
        if StockDataFetcher._network_failed:
            logger.debug(f"使用模拟数据: {symbol}")
            return _generate_mock_stock_data(symbol, start_date, end_date)
        
        cache_key = self.get_cache_key(symbol, start_date, end_date, 'daily')
        cached_data = self._load_from_cache(cache_key)
        if cached_data is not None:
            return cached_data

        for attempt in range(retry_count):
            try:
                if self.source == 'akshare':
                    data = self._get_akshare_daily(symbol, start_date, end_date, adjust)
                elif self.source == 'yfinance':
                    data = self._get_yfinance_daily(symbol, start_date, end_date)
                elif self.source == 'tushare':
                    data = self._get_tushare_daily(symbol, start_date, end_date, adjust)
                else:
                    raise ValueError(f"不支持的数据源: {self.source}")

                if data is not None and not data.empty:
                    self._save_to_cache(cache_key, data)
                    return data

            except Exception as e:
                logger.warning(f"获取数据失败 (尝试 {attempt + 1}/{retry_count}): {e}")
                if attempt < retry_count - 1:
                    time.sleep(1)

        # 所有尝试都失败，标记网络状态并使用模拟数据
        logger.warning(f"网络获取失败，切换到模拟数据模式: {symbol}")
        StockDataFetcher._network_failed = True
        
        # 使用模拟数据
        mock_data = _generate_mock_stock_data(symbol, start_date, end_date)
        if not mock_data.empty:
            self._save_to_cache(cache_key, mock_data)
            return mock_data
        
        return pd.DataFrame()

    def _get_akshare_daily(self, symbol: str, start_date: str, end_date: str, adjust: str) -> pd.DataFrame:
        """通过akshare获取日线数据"""
        try:
            if adjust == 'qfq':
                df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=start_date,
                                         end_date=end_date, adjust="qfq")
            elif adjust == 'hfq':
                df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=start_date,
                                         end_date=end_date, adjust="hfq")
            else:
                df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=start_date,
                                         end_date=end_date, adjust="")

            if df.empty:
                return df

            # 重命名列
            df = df.rename(columns={
                '日期': 'date',
                '开盘': 'open',
                '最高': 'high',
                '最低': 'low',
                '收盘': 'close',
                '成交量': 'volume',
                '成交额': 'amount',
                '振幅': 'amplitude',
                '涨跌幅': 'pct_change',
                '涨跌额': 'change',
                '换手率': 'turnover'
            })

            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')
            df = df.sort_index()

            return df

        except Exception as e:
            logger.error(f"akshare获取数据失败: {e}")
            return pd.DataFrame()

    def _get_yfinance_daily(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """通过yfinance获取日线数据"""
        try:
            # yfinance需要完整的股票代码，如 '000001.SZ'
            if not '.' in symbol:
                symbol = f"{symbol}.SZ"

            ticker = yf.Ticker(symbol)
            df = ticker.history(start=start_date, end=end_date)

            if df.empty:
                return df

            # 重命名列
            df = df.rename(columns={
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume'
            })

            # 添加成交额列（yfinance不直接提供）
            df['amount'] = df['close'] * df['volume']

            # 确保日期索引
            df.index.name = 'date'

            return df

        except Exception as e:
            logger.error(f"yfinance获取数据失败: {e}")
            return pd.DataFrame()

    def _get_tushare_daily(self, symbol: str, start_date: str, end_date: str, adjust: str) -> pd.DataFrame:
        """通过tushare获取日线数据"""
        try:
            pro = ts.pro_api()

            # 转换日期格式
            start_date = start_date.replace('-', '')
            end_date = end_date.replace('-', '')

            # 获取数据
            df = pro.daily(ts_code=symbol, start_date=start_date, end_date=end_date)

            if df.empty:
                return df

            # 重命名列
            df = df.rename(columns={
                'trade_date': 'date',
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'vol': 'volume',
                'amount': 'amount',
                'pct_chg': 'pct_change'
            })

            df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
            df = df.set_index('date')
            df = df.sort_index()

            return df

        except Exception as e:
            logger.error(f"tushare获取数据失败: {e}")
            return pd.DataFrame()

    def get_multiple_daily_data(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        adjust: str = 'qfq'
    ) -> Dict[str, pd.DataFrame]:
        """
        获取多个股票的日线数据

        Parameters
        ----------
        symbols : List[str]
            股票代码列表
        start_date : str
            开始日期
        end_date : str
            结束日期
        adjust : str
            复权类型

        Returns
        -------
        Dict[str, pd.DataFrame]
            股票代码到数据的映射
        """
        results = {}
        for symbol in symbols:
            logger.info(f"获取数据: {symbol}")
            data = self.get_daily_data(symbol, start_date, end_date, adjust)
            if not data.empty:
                results[symbol] = data
            else:
                logger.warning(f"获取数据失败: {symbol}")

        return results

    def get_index_data(
        self,
        index_code: str,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """
        获取指数数据

        Parameters
        ----------
        index_code : str
            指数代码，如 '000300'（沪深300）, '000001'（上证指数）
        start_date : str
            开始日期
        end_date : str
            结束日期

        Returns
        -------
        pd.DataFrame
            指数数据
        """
        try:
            if self.source == 'akshare':
                df = ak.index_zh_a_hist(symbol=index_code, period="daily",
                                         start_date=start_date, end_date=end_date)
                if not df.empty:
                    df = df.rename(columns={
                        '日期': 'date',
                        '开盘': 'open',
                        '最高': 'high',
                        '最低': 'low',
                        '收盘': 'close',
                        '成交量': 'volume',
                        '成交额': 'amount'
                    })
                    df['date'] = pd.to_datetime(df['date'])
                    df = df.set_index('date')
                    return df

        except Exception as e:
            logger.error(f"获取指数数据失败: {e}")

        return pd.DataFrame()

    def get_realtime_quote(self, symbols: List[str]) -> pd.DataFrame:
        """
        获取实时行情

        Parameters
        ----------
        symbols : List[str]
            股票代码列表

        Returns
        -------
        pd.DataFrame
            实时行情数据
        """
        try:
            if self.source == 'akshare':
                # 转换为akshare需要的格式
                symbol_str = ','.join([f'sz{s}' if s.startswith('0') else f'sh{s}' for s in symbols])
                df = ak.stock_zh_a_spot_em()
                # 过滤需要的股票
                df = df[df['代码'].isin(symbols)]
                return df

        except Exception as e:
            logger.error(f"获取实时行情失败: {e}")

        return pd.DataFrame()

    def get_stock_list(self, market: str = 'A') -> pd.DataFrame:
        """
        获取股票列表

        Parameters
        ----------
        market : str
            市场类型，'A'表示A股，'all'表示全部

        Returns
        -------
        pd.DataFrame
            股票列表，包含代码、名称等信息
        """
        # 如果之前网络失败，直接使用模拟数据
        if StockDataFetcher._network_failed:
            logger.info("网络状态异常，使用模拟股票列表")
            return self._get_mock_stock_list(market)
        
        try:
            if self.source == 'akshare':
                # 获取A股列表
                df = ak.stock_info_a_code_name()
                if not df.empty:
                    df = df.rename(columns={'code': 'symbol', 'name': 'name'})
                    
                    # 按市场筛选
                    if market == 'A':
                        # 保留A股（代码以6、0、3开头）
                        df = df[df['symbol'].str.match(r'^(6|0|3)\d{5}')]
                    
                    logger.info(f"获取到 {len(df)} 只股票列表")
                    return df
                    
        except Exception as e:
            logger.error(f"获取股票列表失败: {e}")
            StockDataFetcher._network_failed = True
            logger.warning("网络获取失败，切换到模拟模式")
            return self._get_mock_stock_list(market)
        
        return pd.DataFrame()
    
    def _get_mock_stock_list(self, market: str = 'A') -> pd.DataFrame:
        """获取模拟股票列表"""
        # 扩展模拟股票列表
        extended_mock_list = [
            {'symbol': '000001', 'name': '平安银行'},
            {'symbol': '000002', 'name': '万科A'},
            {'symbol': '000858', 'name': '五粮液'},
            {'symbol': '000333', 'name': '美的集团'},
            {'symbol': '000651', 'name': '格力电器'},
            {'symbol': '002415', 'name': '海康威视'},
            {'symbol': '600036', 'name': '招商银行'},
            {'symbol': '600519', 'name': '贵州茅台'},
            {'symbol': '601318', 'name': '中国平安'},
            {'symbol': '601888', 'name': '中国中免'},
            {'symbol': '300750', 'name': '宁德时代'},
            {'symbol': '300059', 'name': '东方财富'},
            {'symbol': '002594', 'name': '比亚迪'},
            {'symbol': '002475', 'name': '立讯精密'},
            {'symbol': '600276', 'name': '恒瑞医药'},
            {'symbol': '601012', 'name': '隆基绿能'},
            {'symbol': '600900', 'name': '长江电力'},
            {'symbol': '601398', 'name': '工商银行'},
            {'symbol': '600030', 'name': '中信证券'},
            {'symbol': '300015', 'name': '爱尔眼科'},
        ]
        
        df = pd.DataFrame(extended_mock_list)
        if market == 'A':
            df = df[df['symbol'].str.match(r'^(6|0|3)\d{5}')]
        
        logger.info(f"使用模拟股票列表，共 {len(df)} 只股票")
        return df

    def get_stock_basic_info(self, symbol: str) -> Dict[str, Any]:
        """
        获取股票基本信息

        Parameters
        ----------
        symbol : str
            股票代码

        Returns
        -------
        Dict[str, Any]
            股票基本信息
        """
        try:
            if self.source == 'akshare':
                # 获取股票基本信息
                df = ak.stock_individual_info_em(symbol=symbol)
                if not df.empty:
                    info_dict = {}
                    for _, row in df.iterrows():
                        info_dict[row['item']] = row['value']
                    return info_dict
                    
        except Exception as e:
            logger.error(f"获取股票基本信息失败 {symbol}: {e}")
        
        return {}


def main():
    """测试数据获取"""
    fetcher = StockDataFetcher(source='akshare', enable_cache=True)

    # 测试获取单只股票数据
    df = fetcher.get_daily_data(
        symbol='000001',
        start_date='2023-01-01',
        end_date='2023-12-31',
        adjust='qfq'
    )

    print(f"数据形状: {df.shape}")
    print(df.head())

    # 测试获取多只股票数据
    symbols = ['000001', '000002', '000003']
    data_dict = fetcher.get_multiple_daily_data(
        symbols=symbols,
        start_date='2023-01-01',
        end_date='2023-01-31'
    )

    print(f"\n获取到 {len(data_dict)} 只股票数据")

    # 测试获取指数数据
    index_df = fetcher.get_index_data(
        index_code='000300',
        start_date='2023-01-01',
        end_date='2023-12-31'
    )

    print(f"\n指数数据形状: {index_df.shape}")
    print(index_df.head())


if __name__ == '__main__':
    main()