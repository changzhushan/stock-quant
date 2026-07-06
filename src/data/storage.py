import pandas as pd
import numpy as np
import sqlalchemy as sa
from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String, Float, DateTime
import os
import pickle
import json
from datetime import datetime, timedelta
from typing import Optional, Union, List, Dict, Any
from loguru import logger


class DataStorage:
    """数据存储管理器"""

    def __init__(self, storage_type: str = 'file', db_url: str = None, data_dir: str = 'data'):
        """
        初始化数据存储

        Parameters
        ----------
        storage_type : str
            存储类型，'file'（文件系统）或 'database'（数据库）
        db_url : str
            数据库连接URL，如 'sqlite:///data/quant.db'
        data_dir : str
            数据目录路径
        """
        self.storage_type = storage_type
        self.data_dir = data_dir
        self.db_url = db_url

        if not os.path.exists(data_dir):
            os.makedirs(data_dir)

        if storage_type == 'database' and db_url:
            self.engine = create_engine(db_url)
            self.metadata = MetaData()
            self._init_database()
        else:
            self.engine = None
            self.metadata = None

    def _init_database(self):
        """初始化数据库表"""
        try:
            self.stock_data_table = Table(
                'stock_data', self.metadata,
                Column('id', Integer, primary_key=True),
                Column('symbol', String(20), nullable=False),
                Column('date', DateTime, nullable=False),
                Column('open', Float),
                Column('high', Float),
                Column('low', Float),
                Column('close', Float),
                Column('volume', Float),
                Column('amount', Float),
                Column('pct_change', Float),
                Column('turnover', Float),
                Column('adjust', String(10)),
                sa.UniqueConstraint('symbol', 'date', name='unique_symbol_date')
            )

            self.index_data_table = Table(
                'index_data', self.metadata,
                Column('id', Integer, primary_key=True),
                Column('symbol', String(20), nullable=False),
                Column('date', DateTime, nullable=False),
                Column('open', Float),
                Column('high', Float),
                Column('low', Float),
                Column('close', Float),
                Column('volume', Float),
                Column('amount', Float),
                sa.UniqueConstraint('symbol', 'date', name='unique_index_symbol_date')
            )

            self.metadata.create_all(self.engine)
            logger.info("数据库表初始化完成")

        except Exception as e:
            logger.error(f"数据库初始化失败: {e}")

    def save_stock_data(self, symbol: str, data: pd.DataFrame, adjust: str = 'qfq'):
        """
        保存股票数据

        Parameters
        ----------
        symbol : str
            股票代码
        data : pd.DataFrame
            股票数据
        adjust : str
            复权类型
        """
        if data.empty:
            logger.warning(f"数据为空，跳过保存: {symbol}")
            return

        try:
            if self.storage_type == 'file':
                self._save_to_file(symbol, data, adjust)
            elif self.storage_type == 'database':
                self._save_to_database(symbol, data, adjust)
            else:
                raise ValueError(f"不支持的存储类型: {self.storage_type}")

            logger.info(f"数据保存成功: {symbol}, 数据量: {len(data)}")

        except Exception as e:
            logger.error(f"保存数据失败 {symbol}: {e}")

    def _save_to_file(self, symbol: str, data: pd.DataFrame, adjust: str):
        """保存数据到文件"""
        # 创建股票目录
        symbol_dir = os.path.join(self.data_dir, 'processed', symbol)
        if not os.path.exists(symbol_dir):
            os.makedirs(symbol_dir)

        # 保存为CSV
        csv_path = os.path.join(symbol_dir, f"{symbol}_{adjust}.csv")
        data.to_csv(csv_path)

        # 保存为Parquet（更高效）
        parquet_path = os.path.join(symbol_dir, f"{symbol}_{adjust}.parquet")
        data.to_parquet(parquet_path)

        # 保存元数据
        meta_path = os.path.join(symbol_dir, f"{symbol}_meta.json")
        meta_data = {
            'symbol': symbol,
            'adjust': adjust,
            'start_date': data.index.min().strftime('%Y-%m-%d'),
            'end_date': data.index.max().strftime('%Y-%m-%d'),
            'rows': len(data),
            'saved_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta_data, f, ensure_ascii=False, indent=2)

    def _save_to_database(self, symbol: str, data: pd.DataFrame, adjust: str):
        """保存数据到数据库"""
        # 准备数据
        records = []
        for date, row in data.iterrows():
            record = {
                'symbol': symbol,
                'date': date,
                'open': row.get('open'),
                'high': row.get('high'),
                'low': row.get('low'),
                'close': row.get('close'),
                'volume': row.get('volume'),
                'amount': row.get('amount'),
                'pct_change': row.get('pct_change', None),
                'turnover': row.get('turnover', None),
                'adjust': adjust
            }
            records.append(record)

        # 批量插入（使用upsert）
        with self.engine.connect() as conn:
            for record in records:
                stmt = sa.dialects.postgresql.insert(self.stock_data_table).values(**record)
                stmt = stmt.on_conflict_do_update(
                    index_elements=['symbol', 'date'],
                    set_=record
                )
                conn.execute(stmt)
            conn.commit()

    def load_stock_data(self, symbol: str, adjust: str = 'qfq', 
                        start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        加载股票数据

        Parameters
        ----------
        symbol : str
            股票代码
        adjust : str
            复权类型
        start_date : str
            开始日期
        end_date : str
            结束日期

        Returns
        -------
        pd.DataFrame
            股票数据
        """
        try:
            if self.storage_type == 'file':
                return self._load_from_file(symbol, adjust, start_date, end_date)
            elif self.storage_type == 'database':
                return self._load_from_database(symbol, adjust, start_date, end_date)
            else:
                raise ValueError(f"不支持的存储类型: {self.storage_type}")

        except Exception as e:
            logger.error(f"加载数据失败 {symbol}: {e}")
            return pd.DataFrame()

    def _load_from_file(self, symbol: str, adjust: str, start_date: str, end_date: str) -> pd.DataFrame:
        """从文件加载数据"""
        # 尝试加载Parquet文件
        parquet_path = os.path.join(self.data_dir, 'processed', symbol, f"{symbol}_{adjust}.parquet")
        csv_path = os.path.join(self.data_dir, 'processed', symbol, f"{symbol}_{adjust}.csv")

        if os.path.exists(parquet_path):
            df = pd.read_parquet(parquet_path)
        elif os.path.exists(csv_path):
            df = pd.read_csv(csv_path, index_col='date', parse_dates=True)
        else:
            logger.warning(f"数据文件不存在: {symbol}")
            return pd.DataFrame()

        # 过滤日期范围
        if start_date:
            start_date = pd.to_datetime(start_date)
            df = df[df.index >= start_date]

        if end_date:
            end_date = pd.to_datetime(end_date)
            df = df[df.index <= end_date]

        return df

    def _load_from_database(self, symbol: str, adjust: str, start_date: str, end_date: str) -> pd.DataFrame:
        """从数据库加载数据"""
        query = sa.select(self.stock_data_table).where(
            self.stock_data_table.c.symbol == symbol,
            self.stock_data_table.c.adjust == adjust
        )

        if start_date:
            query = query.where(self.stock_data_table.c.date >= start_date)
        if end_date:
            query = query.where(self.stock_data_table.c.date <= end_date)

        query = query.order_by(self.stock_data_table.c.date)

        with self.engine.connect() as conn:
            result = conn.execute(query)
            rows = result.fetchall()

        if not rows:
            return pd.DataFrame()

        # 转换为DataFrame
        df = pd.DataFrame(rows, columns=result.keys())
        df = df.set_index('date')
        df = df.sort_index()

        # 删除不必要的列
        columns_to_drop = ['id', 'symbol', 'adjust']
        df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

        return df

    def save_index_data(self, symbol: str, data: pd.DataFrame):
        """
        保存指数数据

        Parameters
        ----------
        symbol : str
            指数代码
        data : pd.DataFrame
            指数数据
        """
        if data.empty:
            logger.warning(f"指数数据为空，跳过保存: {symbol}")
            return

        try:
            if self.storage_type == 'file':
                self._save_index_to_file(symbol, data)
            elif self.storage_type == 'database':
                self._save_index_to_database(symbol, data)

            logger.info(f"指数数据保存成功: {symbol}, 数据量: {len(data)}")

        except Exception as e:
            logger.error(f"保存指数数据失败 {symbol}: {e}")

    def _save_index_to_file(self, symbol: str, data: pd.DataFrame):
        """保存指数数据到文件"""
        index_dir = os.path.join(self.data_dir, 'processed', 'indices')
        if not os.path.exists(index_dir):
            os.makedirs(index_dir)

        # 保存为CSV
        csv_path = os.path.join(index_dir, f"{symbol}.csv")
        data.to_csv(csv_path)

        # 保存为Parquet
        parquet_path = os.path.join(index_dir, f"{symbol}.parquet")
        data.to_parquet(parquet_path)

    def _save_index_to_database(self, symbol: str, data: pd.DataFrame):
        """保存指数数据到数据库"""
        records = []
        for date, row in data.iterrows():
            record = {
                'symbol': symbol,
                'date': date,
                'open': row.get('open'),
                'high': row.get('high'),
                'low': row.get('low'),
                'close': row.get('close'),
                'volume': row.get('volume'),
                'amount': row.get('amount')
            }
            records.append(record)

        with self.engine.connect() as conn:
            for record in records:
                stmt = sa.dialects.postgresql.insert(self.index_data_table).values(**record)
                stmt = stmt.on_conflict_do_update(
                    index_elements=['symbol', 'date'],
                    set_=record
                )
                conn.execute(stmt)
            conn.commit()

    def load_index_data(self, symbol: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        加载指数数据

        Parameters
        ----------
        symbol : str
            指数代码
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
            if self.storage_type == 'file':
                return self._load_index_from_file(symbol, start_date, end_date)
            elif self.storage_type == 'database':
                return self._load_index_from_database(symbol, start_date, end_date)
            else:
                raise ValueError(f"不支持的存储类型: {self.storage_type}")

        except Exception as e:
            logger.error(f"加载指数数据失败 {symbol}: {e}")
            return pd.DataFrame()

    def _load_index_from_file(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """从文件加载指数数据"""
        index_dir = os.path.join(self.data_dir, 'processed', 'indices')
        parquet_path = os.path.join(index_dir, f"{symbol}.parquet")
        csv_path = os.path.join(index_dir, f"{symbol}.csv")

        if os.path.exists(parquet_path):
            df = pd.read_parquet(parquet_path)
        elif os.path.exists(csv_path):
            df = pd.read_csv(csv_path, index_col='date', parse_dates=True)
        else:
            logger.warning(f"指数数据文件不存在: {symbol}")
            return pd.DataFrame()

        # 过滤日期范围
        if start_date:
            start_date = pd.to_datetime(start_date)
            df = df[df.index >= start_date]

        if end_date:
            end_date = pd.to_datetime(end_date)
            df = df[df.index <= end_date]

        return df

    def _load_index_from_database(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """从数据库加载指数数据"""
        query = sa.select(self.index_data_table).where(
            self.index_data_table.c.symbol == symbol
        )

        if start_date:
            query = query.where(self.index_data_table.c.date >= start_date)
        if end_date:
            query = query.where(self.index_data_table.c.date <= end_date)

        query = query.order_by(self.index_data_table.c.date)

        with self.engine.connect() as conn:
            result = conn.execute(query)
            rows = result.fetchall()

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows, columns=result.keys())
        df = df.set_index('date')
        df = df.sort_index()
        df = df.drop(columns=['id', 'symbol'])

        return df

    def get_available_symbols(self, adjust: str = 'qfq') -> List[str]:
        """
        获取可用的股票代码列表

        Parameters
        ----------
        adjust : str
            复权类型

        Returns
        -------
        List[str]
            股票代码列表
        """
        symbols = []

        try:
            if self.storage_type == 'file':
                processed_dir = os.path.join(self.data_dir, 'processed')
                if os.path.exists(processed_dir):
                    for item in os.listdir(processed_dir):
                        item_path = os.path.join(processed_dir, item)
                        if os.path.isdir(item_path) and not item.startswith('.'):
                            # 检查是否存在对应的数据文件
                            csv_path = os.path.join(item_path, f"{item}_{adjust}.csv")
                            parquet_path = os.path.join(item_path, f"{item}_{adjust}.parquet")
                            if os.path.exists(csv_path) or os.path.exists(parquet_path):
                                symbols.append(item)

            elif self.storage_type == 'database':
                query = sa.select(
                    sa.distinct(self.stock_data_table.c.symbol)
                ).where(self.stock_data_table.c.adjust == adjust)

                with self.engine.connect() as conn:
                    result = conn.execute(query)
                    symbols = [row[0] for row in result]

        except Exception as e:
            logger.error(f"获取可用股票代码失败: {e}")

        return sorted(symbols)

    def get_data_info(self, symbol: str, adjust: str = 'qfq') -> Dict[str, Any]:
        """
        获取数据信息

        Parameters
        ----------
        symbol : str
            股票代码
        adjust : str
            复权类型

        Returns
        -------
        Dict[str, Any]
            数据信息
        """
        info = {
            'symbol': symbol,
            'adjust': adjust,
            'available': False,
            'start_date': None,
            'end_date': None,
            'rows': 0
        }

        try:
            df = self.load_stock_data(symbol, adjust)
            if not df.empty:
                info['available'] = True
                info['start_date'] = df.index.min().strftime('%Y-%m-%d')
                info['end_date'] = df.index.max().strftime('%Y-%m-%d')
                info['rows'] = len(df)

        except Exception as e:
            logger.error(f"获取数据信息失败 {symbol}: {e}")

        return info


def main():
    """测试数据存储"""
    # 测试文件存储
    file_storage = DataStorage(storage_type='file', data_dir='data')

    # 创建示例数据
    dates = pd.date_range('2023-01-01', '2023-01-10', freq='D')
    df = pd.DataFrame({
        'open': np.random.randn(10) * 10 + 100,
        'high': np.random.randn(10) * 10 + 105,
        'low': np.random.randn(10) * 10 + 95,
        'close': np.random.randn(10) * 10 + 102,
        'volume': np.random.randint(1000000, 10000000, 10),
        'amount': np.random.randn(10) * 10000000 + 50000000
    }, index=dates)

    # 保存数据
    file_storage.save_stock_data('000001', df, adjust='qfq')
    print("数据保存完成")

    # 加载数据
    loaded_df = file_storage.load_stock_data('000001', adjust='qfq')
    print(f"加载数据形状: {loaded_df.shape}")
    print(loaded_df.head())

    # 获取可用股票代码
    symbols = file_storage.get_available_symbols()
    print(f"可用股票代码: {symbols}")

    # 获取数据信息
    info = file_storage.get_data_info('000001')
    print(f"数据信息: {info}")


if __name__ == '__main__':
    main()