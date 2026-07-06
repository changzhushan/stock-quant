import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
import time
import threading
import queue
import json
import os
from loguru import logger


class Order:
    """订单类"""
    
    def __init__(self, order_id: str, symbol: str, order_type: str, 
                 quantity: float, price: Optional[float] = None,
                 order_time: Optional[datetime] = None):
        """
        初始化订单
        
        Parameters
        ----------
        order_id : str
            订单ID
        symbol : str
            股票代码
        order_type : str
            订单类型：'BUY' 或 'SELL'
        quantity : float
            数量
        price : Optional[float]
            价格，None表示市价单
        order_time : Optional[datetime]
            订单时间
        """
        self.order_id = order_id
        self.symbol = symbol
        self.order_type = order_type.upper()
        self.quantity = quantity
        self.price = price
        self.order_time = order_time or datetime.now()
        self.status = 'PENDING'  # PENDING, FILLED, PARTIALLY_FILLED, CANCELLED, REJECTED
        self.filled_quantity = 0
        self.filled_price = 0
        self.filled_time = None
        self.commission = 0
        
    def fill(self, quantity: float, price: float, commission: float = 0):
        """
        成交订单
        
        Parameters
        ----------
        quantity : float
            成交数量
        price : float
            成交价格
        commission : float
            佣金
        """
        self.filled_quantity = quantity
        self.filled_price = price
        self.commission = commission
        self.filled_time = datetime.now()
        
        if quantity == self.quantity:
            self.status = 'FILLED'
        elif quantity > 0:
            self.status = 'PARTIALLY_FILLED'
            
    def cancel(self):
        """取消订单"""
        if self.status == 'PENDING':
            self.status = 'CANCELLED'
            
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'order_id': self.order_id,
            'symbol': self.symbol,
            'order_type': self.order_type,
            'quantity': self.quantity,
            'price': self.price,
            'order_time': self.order_time.strftime('%Y-%m-%d %H:%M:%S'),
            'status': self.status,
            'filled_quantity': self.filled_quantity,
            'filled_price': self.filled_price,
            'filled_time': self.filled_time.strftime('%Y-%m-%d %H:%M:%S') if self.filled_time else None,
            'commission': self.commission
        }


class Position:
    """持仓类"""
    
    def __init__(self, symbol: str, quantity: float = 0, avg_cost: float = 0):
        """
        初始化持仓
        
        Parameters
        ----------
        symbol : str
            股票代码
        quantity : float
            持仓数量
        avg_cost : float
            平均成本
        """
        self.symbol = symbol
        self.quantity = quantity
        self.avg_cost = avg_cost
        self.realized_pnl = 0  # 已实现盈亏
        self.unrealized_pnl = 0  # 未实现盈亏
        self.market_value = 0  # 市值
        
    def update(self, market_price: float):
        """
        更新持仓市值和未实现盈亏
        
        Parameters
        ----------
        market_price : float
            市场价格
        """
        self.market_value = self.quantity * market_price
        if self.quantity > 0:
            self.unrealized_pnl = (market_price - self.avg_cost) * self.quantity
        else:
            self.unrealized_pnl = 0
            
    def buy(self, quantity: float, price: float, commission: float = 0):
        """
        买入股票
        
        Parameters
        ----------
        quantity : float
            买入数量
        price : float
            买入价格
        commission : float
            佣金
        """
        total_cost = quantity * price + commission
        
        if self.quantity == 0:
            self.avg_cost = price + commission / quantity
        else:
            # 计算新的平均成本
            total_quantity = self.quantity + quantity
            self.avg_cost = (self.quantity * self.avg_cost + total_cost) / total_quantity
            
        self.quantity += quantity
        
    def sell(self, quantity: float, price: float, commission: float = 0):
        """
        卖出股票
        
        Parameters
        ----------
        quantity : float
            卖出数量
        price : float
            卖出价格
        commission : float
            佣金
        """
        if quantity > self.quantity:
            raise ValueError(f"卖出数量 {quantity} 超过持仓数量 {self.quantity}")
            
        # 计算已实现盈亏
        pnl = (price - self.avg_cost) * quantity - commission
        self.realized_pnl += pnl
        
        # 更新持仓
        self.quantity -= quantity
        if self.quantity == 0:
            self.avg_cost = 0
            
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'symbol': self.symbol,
            'quantity': self.quantity,
            'avg_cost': self.avg_cost,
            'market_value': self.market_value,
            'realized_pnl': self.realized_pnl,
            'unrealized_pnl': self.unrealized_pnl
        }


class TradingSimulator:
    """交易模拟器"""
    
    def __init__(self, initial_capital: float = 100000.0, 
                 commission_rate: float = 0.0003,
                 slippage: float = 0.0001,
                 data_feed = None):
        """
        初始化交易模拟器
        
        Parameters
        ----------
        initial_capital : float
            初始资金
        commission_rate : float
            佣金费率
        slippage : float
            滑点
        data_feed : 
            数据源
        """
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage = slippage
        self.data_feed = data_feed
        
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self.orders: Dict[str, Order] = {}
        self.order_history: List[Dict[str, Any]] = []
        self.trade_history: List[Dict[str, Any]] = []
        self.portfolio_value = initial_capital
        self.portfolio_history: List[Dict[str, Any]] = []
        
        self.running = False
        self.current_time = None
        self.order_id_counter = 0
        
        logger.info(f"交易模拟器初始化完成，初始资金: ¥{initial_capital:,.2f}")
        
    def _generate_order_id(self) -> str:
        """生成订单ID"""
        self.order_id_counter += 1
        return f"ORDER_{self.order_id_counter:08d}"
        
    def place_order(self, symbol: str, order_type: str, quantity: float, 
                   price: Optional[float] = None) -> str:
        """
        下单
        
        Parameters
        ----------
        symbol : str
            股票代码
        order_type : str
            订单类型：'BUY' 或 'SELL'
        quantity : float
            数量
        price : Optional[float]
            价格，None表示市价单
            
        Returns
        -------
        str
            订单ID
        """
        order_id = self._generate_order_id()
        order = Order(
            order_id=order_id,
            symbol=symbol,
            order_type=order_type,
            quantity=quantity,
            price=price,
            order_time=self.current_time or datetime.now()
        )
        
        self.orders[order_id] = order
        logger.info(f"下单: {order_id} {symbol} {order_type} {quantity} @ {price or '市价'}")
        
        return order_id
        
    def cancel_order(self, order_id: str) -> bool:
        """
        撤单
        
        Parameters
        ----------
        order_id : str
            订单ID
            
        Returns
        -------
        bool
            是否成功
        """
        if order_id in self.orders and self.orders[order_id].status == 'PENDING':
            self.orders[order_id].cancel()
            logger.info(f"撤单: {order_id}")
            return True
        return False
        
    def get_order_status(self, order_id: str) -> Optional[Dict[str, Any]]:
        """
        获取订单状态
        
        Parameters
        ----------
        order_id : str
            订单ID
            
        Returns
        -------
        Optional[Dict[str, Any]]
            订单状态
        """
        if order_id in self.orders:
            return self.orders[order_id].to_dict()
        return None
        
    def get_position(self, symbol: str) -> Optional[Position]:
        """
        获取持仓
        
        Parameters
        ----------
        symbol : str
            股票代码
            
        Returns
        -------
        Optional[Position]
            持仓
        """
        return self.positions.get(symbol)
        
    def get_all_positions(self) -> Dict[str, Position]:
        """
        获取所有持仓
        
        Returns
        -------
        Dict[str, Position]
            所有持仓
        """
        return self.positions.copy()
        
    def get_portfolio_value(self) -> float:
        """
        获取组合价值
        
        Returns
        -------
        float
            组合价值
        """
        return self.portfolio_value
        
    def update_market_data(self, market_data: Dict[str, float]):
        """
        更新市场数据
        
        Parameters
        ----------
        market_data : Dict[str, float]
            市场数据 {symbol: price}
        """
        # 更新持仓市值
        total_position_value = 0
        for symbol, position in self.positions.items():
            if symbol in market_data:
                price = market_data[symbol]
                position.update(price)
                total_position_value += position.market_value
                
        # 计算组合价值
        self.portfolio_value = self.cash + total_position_value
        
        # 记录组合历史
        self.portfolio_history.append({
            'timestamp': self.current_time or datetime.now(),
            'portfolio_value': self.portfolio_value,
            'cash': self.cash,
            'position_value': total_position_value
        })
        
        # 执行订单匹配
        self._match_orders(market_data)
        
    def _match_orders(self, market_data: Dict[str, float]):
        """执行订单匹配"""
        orders_to_remove = []
        
        for order_id, order in self.orders.items():
            if order.status != 'PENDING':
                continue
                
            if order.symbol not in market_data:
                continue
                
            market_price = market_data[order.symbol]
            
            # 计算成交价格（考虑滑点）
            if order.order_type == 'BUY':
                execution_price = market_price * (1 + self.slippage)
            else:  # SELL
                execution_price = market_price * (1 - self.slippage)
                
            # 检查价格条件
            if order.price is not None:
                if order.order_type == 'BUY' and execution_price > order.price:
                    continue  # 买入限价单，市场价格高于限价，不成交
                if order.order_type == 'SELL' and execution_price < order.price:
                    continue  # 卖出限价单，市场价格低于限价，不成交
                    
            # 计算佣金
            commission = order.quantity * execution_price * self.commission_rate
            
            # 检查资金/持仓是否充足
            if order.order_type == 'BUY':
                required_cash = order.quantity * execution_price + commission
                if required_cash > self.cash:
                    logger.warning(f"资金不足，订单 {order_id} 无法成交")
                    order.status = 'REJECTED'
                    continue
            else:  # SELL
                if order.symbol not in self.positions or \
                   self.positions[order.symbol].quantity < order.quantity:
                    logger.warning(f"持仓不足，订单 {order_id} 无法成交")
                    order.status = 'REJECTED'
                    continue
                    
            # 执行成交
            order.fill(order.quantity, execution_price, commission)
            
            # 更新资金和持仓
            if order.order_type == 'BUY':
                self.cash -= (order.quantity * execution_price + commission)
                
                if order.symbol not in self.positions:
                    self.positions[order.symbol] = Position(order.symbol)
                    
                self.positions[order.symbol].buy(order.quantity, execution_price, commission)
            else:  # SELL
                self.cash += (order.quantity * execution_price - commission)
                self.positions[order.symbol].sell(order.quantity, execution_price, commission)
                
                # 如果持仓为0，移除持仓记录
                if self.positions[order.symbol].quantity == 0:
                    del self.positions[order.symbol]
                    
            # 记录交易
            trade_record = {
                'timestamp': self.current_time or datetime.now(),
                'order_id': order_id,
                'symbol': order.symbol,
                'order_type': order.order_type,
                'quantity': order.quantity,
                'price': execution_price,
                'commission': commission,
                'cash': self.cash,
                'portfolio_value': self.portfolio_value
            }
            self.trade_history.append(trade_record)
            
            orders_to_remove.append(order_id)
            
            logger.info(f"订单成交: {order_id} {order.symbol} {order.order_type} "
                       f"{order.quantity} @ {execution_price:.2f}")
                       
        # 移除已成交的订单
        for order_id in orders_to_remove:
            order = self.orders.pop(order_id)
            self.order_history.append(order.to_dict())
            
    def get_portfolio_summary(self) -> Dict[str, Any]:
        """
        获取组合摘要
        
        Returns
        -------
        Dict[str, Any]
            组合摘要
        """
        total_position_value = sum(p.market_value for p in self.positions.values())
        total_realized_pnl = sum(p.realized_pnl for p in self.positions.values())
        total_unrealized_pnl = sum(p.unrealized_pnl for p in self.positions.values())
        
        return {
            'cash': self.cash,
            'total_position_value': total_position_value,
            'portfolio_value': self.portfolio_value,
            'total_realized_pnl': total_realized_pnl,
            'total_unrealized_pnl': total_unrealized_pnl,
            'total_return': (self.portfolio_value - self.initial_capital) / self.initial_capital,
            'positions_count': len(self.positions),
            'open_orders_count': len([o for o in self.orders.values() if o.status == 'PENDING'])
        }
        
    def get_performance_report(self) -> Dict[str, Any]:
        """
        获取绩效报告
        
        Returns
        -------
        Dict[str, Any]
            绩效报告
        """
        if len(self.portfolio_history) < 2:
            return {}
            
        # 计算收益
        portfolio_values = [h['portfolio_value'] for h in self.portfolio_history]
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        if len(returns) == 0:
            return {}
            
        # 计算基本指标
        total_return = (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0]
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        annual_volatility = np.std(returns) * np.sqrt(252)
        sharpe_ratio = annual_return / annual_volatility if annual_volatility > 0 else 0
        
        # 最大回撤
        cumulative = np.cumprod(1 + np.array(returns))
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = np.min(drawdown)
        
        # 交易统计
        total_trades = len(self.trade_history)
        winning_trades = len([t for t in self.trade_history if 
                            (t['order_type'] == 'SELL' and t['price'] > 0)])
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': total_trades,
            'win_rate': win_rate,
            'final_portfolio_value': portfolio_values[-1],
            'initial_capital': self.initial_capital
        }
        
    def save_results(self, output_dir: str = 'results'):
        """
        保存结果
        
        Parameters
        ----------
        output_dir : str
            输出目录
        """
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # 保存订单历史
        orders_file = os.path.join(output_dir, 'orders.json')
        with open(orders_file, 'w', encoding='utf-8') as f:
            json.dump(self.order_history, f, ensure_ascii=False, indent=2, default=str)
            
        # 保存交易历史
        trades_file = os.path.join(output_dir, 'trades.json')
        with open(trades_file, 'w', encoding='utf-8') as f:
            json.dump(self.trade_history, f, ensure_ascii=False, indent=2, default=str)
            
        # 保存组合历史
        portfolio_file = os.path.join(output_dir, 'portfolio_history.json')
        with open(portfolio_file, 'w', encoding='utf-8') as f:
            json.dump(self.portfolio_history, f, ensure_ascii=False, indent=2, default=str)
            
        # 保存绩效报告
        performance = self.get_performance_report()
        if performance:
            perf_file = os.path.join(output_dir, 'performance.json')
            with open(perf_file, 'w', encoding='utf-8') as f:
                json.dump(performance, f, ensure_ascii=False, indent=2)
                
        logger.info(f"结果已保存到: {output_dir}")
        
    def run_backtest(self, data: pd.DataFrame, strategy, 
                    symbols: List[str], initial_capital: float = None):
        """
        运行回测
        
        Parameters
        ----------
        data : pd.DataFrame
            历史数据
        strategy : 
            策略
        symbols : List[str]
            股票代码列表
        initial_capital : float
            初始资金
        """
        if initial_capital is not None:
            self.initial_capital = initial_capital
            self.cash = initial_capital
            self.portfolio_value = initial_capital
            
        logger.info(f"开始回测，初始资金: ¥{self.initial_capital:,.2f}")
        
        # 按日期排序
        if isinstance(data.index, pd.DatetimeIndex):
            dates = sorted(data.index.unique())
        else:
            dates = sorted(data.index)
            
        for date in dates:
            self.current_time = date
            
            # 获取当日市场数据
            daily_data = data.loc[date]
            market_data = {}
            
            if isinstance(daily_data, pd.DataFrame):
                for symbol in symbols:
                    if symbol in daily_data.index:
                        market_data[symbol] = daily_data.loc[symbol]['close']
            else:
                # 单只股票
                for symbol in symbols:
                    market_data[symbol] = daily_data['close']
                    
            # 更新市场数据
            self.update_market_data(market_data)
            
            # 获取策略信号
            try:
                signals = strategy.generate_signals(data.loc[:date])
                
                # 执行策略信号
                for symbol, signal_df in signals.items():
                    if symbol in market_data and not signal_df.empty:
                        signal = signal_df.iloc[-1]['signal']
                        
                        if signal == 1:  # 买入信号
                            # 检查是否已有持仓
                            position = self.get_position(symbol)
                            if position is None or position.quantity == 0:
                                # 计算买入数量
                                price = market_data[symbol]
                                max_shares = int(self.cash / (price * (1 + self.commission_rate + self.slippage)))
                                
                                if max_shares > 0:
                                    self.place_order(symbol, 'BUY', max_shares, price)
                                    
                        elif signal == -1:  # 卖出信号
                            position = self.get_position(symbol)
                            if position and position.quantity > 0:
                                self.place_order(symbol, 'SELL', position.quantity, market_data[symbol])
                                
            except Exception as e:
                logger.error(f"策略执行错误: {e}")
                
        # 回测结束，平仓所有持仓
        logger.info("回测结束，平仓所有持仓")
        for symbol, position in list(self.positions.items()):
            if position.quantity > 0 and symbol in market_data:
                self.place_order(symbol, 'SELL', position.quantity, market_data[symbol])
                
        # 执行最后一批订单
        self.update_market_data(market_data)
        
        # 生成绩效报告
        performance = self.get_performance_report()
        logger.info(f"回测完成，总收益: {performance.get('total_return', 0):.2%}")
        
        return performance


def main():
    """测试交易模拟器"""
    # 创建示例数据
    dates = pd.date_range('2023-01-01', '2023-01-10', freq='D')
    np.random.seed(42)
    
    data = pd.DataFrame({
        'open': np.random.randn(len(dates)) * 10 + 100,
        'high': np.random.randn(len(dates)) * 10 + 105,
        'low': np.random.randn(len(dates)) * 10 + 95,
        'close': np.random.randn(len(dates)) * 10 + 102,
        'volume': np.random.randint(1000000, 10000000, len(dates))
    }, index=dates)
    
    print(f"示例数据形状: {data.shape}")
    
    # 创建交易模拟器
    simulator = TradingSimulator(
        initial_capital=100000,
        commission_rate=0.0003,
        slippage=0.0001
    )
    
    # 模拟一些交易
    print("\n模拟交易:")
    
    # 第一天：买入100股
    simulator.current_time = dates[0]
    market_data = {'TEST': data['close'].iloc[0]}
    simulator.update_market_data(market_data)
    
    order_id = simulator.place_order('TEST', 'BUY', 100, data['close'].iloc[0])
    simulator.update_market_data(market_data)
    
    # 获取订单状态
    order_status = simulator.get_order_status(order_id)
    print(f"订单状态: {order_status['status']}")
    
    # 获取持仓
    position = simulator.get_position('TEST')
    if position:
        print(f"持仓: {position.quantity} 股，平均成本: {position.avg_cost:.2f}")
    
    # 获取组合摘要
    summary = simulator.get_portfolio_summary()
    print(f"组合价值: ¥{summary['portfolio_value']:,.2f}")
    print(f"现金: ¥{summary['cash']:,.2f}")
    
    # 第五天：卖出50股
    simulator.current_time = dates[4]
    market_data = {'TEST': data['close'].iloc[4]}
    simulator.update_market_data(market_data)
    
    order_id2 = simulator.place_order('TEST', 'SELL', 50, data['close'].iloc[4])
    simulator.update_market_data(market_data)
    
    # 获取绩效报告
    performance = simulator.get_performance_report()
    if performance:
        print(f"\n绩效报告:")
        print(f"总收益: {performance['total_return']:.2%}")
        print(f"总交易次数: {performance['total_trades']}")
    
    # 保存结果
    simulator.save_results('test_results')
    print("\n结果已保存到 'test_results' 目录")


if __name__ == '__main__':
    main()