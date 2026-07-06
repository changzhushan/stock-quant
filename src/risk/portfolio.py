import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from loguru import logger
import warnings
warnings.filterwarnings('ignore')


class PortfolioOptimizer:
    """投资组合优化器"""

    def __init__(self, risk_free_rate: float = 0.03):
        """
        初始化投资组合优化器

        Parameters
        ----------
        risk_free_rate : float
            无风险利率
        """
        self.risk_free_rate = risk_free_rate
        
    def calculate_portfolio_metrics(self, returns: pd.DataFrame, 
                                  weights: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        计算投资组合指标

        Parameters
        ----------
        returns : pd.DataFrame
            资产收益率数据，每列代表一个资产
        weights : Optional[np.ndarray]
            资产权重，如果不提供则使用等权重

        Returns
        -------
        Dict[str, float]
            投资组合指标
        """
        if returns.empty:
            return {}
            
        # 默认等权重
        if weights is None:
            n_assets = returns.shape[1]
            weights = np.ones(n_assets) / n_assets
            
        # 计算投资组合收益率
        portfolio_returns = returns.dot(weights)
        
        # 计算基本指标
        total_return = (1 + portfolio_returns).prod() - 1
        annual_return = (1 + total_return) ** (252 / len(portfolio_returns)) - 1
        
        # 波动率
        portfolio_volatility = portfolio_returns.std() * np.sqrt(252)
        
        # 夏普比率
        sharpe_ratio = (annual_return - self.risk_free_rate) / portfolio_volatility if portfolio_volatility > 0 else 0
        
        # 索提诺比率
        downside_returns = portfolio_returns[portfolio_returns < 0]
        downside_volatility = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino_ratio = (annual_return - self.risk_free_rate) / downside_volatility if downside_volatility > 0 else 0
        
        # 最大回撤
        cumulative = (1 + portfolio_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # VaR (在险价值)
        var_95 = np.percentile(portfolio_returns, 5)
        var_99 = np.percentile(portfolio_returns, 1)
        
        # CVaR (条件在险价值)
        cvar_95 = portfolio_returns[portfolio_returns <= var_95].mean()
        cvar_99 = portfolio_returns[portfolio_returns <= var_99].mean()
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': portfolio_volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'var_95': var_95,
            'var_99': var_99,
            'cvar_95': cvar_95,
            'cvar_99': cvar_99,
            'weights': weights.tolist()
        }
        
    def optimize_max_sharpe(self, returns: pd.DataFrame, 
                          short_selling: bool = False) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        最大化夏普比率优化

        Parameters
        ----------
        returns : pd.DataFrame
            资产收益率数据
        short_selling : bool
            是否允许卖空

        Returns
        -------
        Tuple[np.ndarray, Dict[str, float]]
            最优权重和投资组合指标
        """
        try:
            from scipy.optimize import minimize
            
            n_assets = returns.shape[1]
            
            # 定义目标函数（负夏普比率）
            def negative_sharpe(weights):
                port_return = returns.dot(weights).mean() * 252
                port_vol = returns.dot(weights).std() * np.sqrt(252)
                sharpe = (port_return - self.risk_free_rate) / port_vol if port_vol > 0 else 0
                return -sharpe
                
            # 约束条件
            constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]  # 权重和为1
            
            # 边界条件
            if short_selling:
                bounds = [(-1, 1) for _ in range(n_assets)]  # 允许卖空
            else:
                bounds = [(0, 1) for _ in range(n_assets)]  # 不允许卖空
                
            # 初始权重
            initial_weights = np.ones(n_assets) / n_assets
            
            # 优化
            result = minimize(
                negative_sharpe,
                initial_weights,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
            
            if result.success:
                optimal_weights = result.x
                metrics = self.calculate_portfolio_metrics(returns, optimal_weights)
                return optimal_weights, metrics
            else:
                logger.warning("夏普比率优化失败，使用等权重")
                return initial_weights, self.calculate_portfolio_metrics(returns, initial_weights)
                
        except ImportError:
            logger.warning("scipy未安装，使用等权重")
            n_assets = returns.shape[1]
            weights = np.ones(n_assets) / n_assets
            return weights, self.calculate_portfolio_metrics(returns, weights)
            
    def optimize_min_variance(self, returns: pd.DataFrame,
                            short_selling: bool = False) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        最小化方差优化

        Parameters
        ----------
        returns : pd.DataFrame
            资产收益率数据
        short_selling : bool
            是否允许卖空

        Returns
        -------
        Tuple[np.ndarray, Dict[str, float]]
            最优权重和投资组合指标
        """
        try:
            from scipy.optimize import minimize
            
            n_assets = returns.shape[1]
            
            # 定义目标函数（方差）
            def portfolio_variance(weights):
                port_vol = returns.dot(weights).std() * np.sqrt(252)
                return port_vol
                
            # 约束条件
            constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]  # 权重和为1
            
            # 边界条件
            if short_selling:
                bounds = [(-1, 1) for _ in range(n_assets)]
            else:
                bounds = [(0, 1) for _ in range(n_assets)]
                
            # 初始权重
            initial_weights = np.ones(n_assets) / n_assets
            
            # 优化
            result = minimize(
                portfolio_variance,
                initial_weights,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
            
            if result.success:
                optimal_weights = result.x
                metrics = self.calculate_portfolio_metrics(returns, optimal_weights)
                return optimal_weights, metrics
            else:
                logger.warning("最小方差优化失败，使用等权重")
                return initial_weights, self.calculate_portfolio_metrics(returns, initial_weights)
                
        except ImportError:
            logger.warning("scipy未安装，使用等权重")
            n_assets = returns.shape[1]
            weights = np.ones(n_assets) / n_assets
            return weights, self.calculate_portfolio_metrics(returns, weights)
            
    def optimize_max_return(self, returns: pd.DataFrame,
                          target_volatility: float = 0.15,
                          short_selling: bool = False) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        在给定波动率约束下最大化收益

        Parameters
        ----------
        returns : pd.DataFrame
            资产收益率数据
        target_volatility : float
            目标波动率
        short_selling : bool
            是否允许卖空

        Returns
        -------
        Tuple[np.ndarray, Dict[str, float]]
            最优权重和投资组合指标
        """
        try:
            from scipy.optimize import minimize
            
            n_assets = returns.shape[1]
            
            # 定义目标函数（负收益）
            def negative_return(weights):
                port_return = returns.dot(weights).mean() * 252
                return -port_return
                
            # 定义波动率约束
            def volatility_constraint(weights):
                port_vol = returns.dot(weights).std() * np.sqrt(252)
                return target_volatility - port_vol
                
            # 约束条件
            constraints = [
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},  # 权重和为1
                {'type': 'ineq', 'fun': volatility_constraint}   # 波动率约束
            ]
            
            # 边界条件
            if short_selling:
                bounds = [(-1, 1) for _ in range(n_assets)]
            else:
                bounds = [(0, 1) for _ in range(n_assets)]
                
            # 初始权重
            initial_weights = np.ones(n_assets) / n_assets
            
            # 优化
            result = minimize(
                negative_return,
                initial_weights,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
            
            if result.success:
                optimal_weights = result.x
                metrics = self.calculate_portfolio_metrics(returns, optimal_weights)
                return optimal_weights, metrics
            else:
                logger.warning("最大收益优化失败，使用等权重")
                return initial_weights, self.calculate_portfolio_metrics(returns, initial_weights)
                
        except ImportError:
            logger.warning("scipy未安装，使用等权重")
            n_assets = returns.shape[1]
            weights = np.ones(n_assets) / n_assets
            return weights, self.calculate_portfolio_metrics(returns, weights)
            
    def efficient_frontier(self, returns: pd.DataFrame, 
                         num_portfolios: int = 100,
                         short_selling: bool = False) -> pd.DataFrame:
        """
        计算有效前沿

        Parameters
        ----------
        returns : pd.DataFrame
            资产收益率数据
        num_portfolios : int
            投资组合数量
        short_selling : bool
            是否允许卖空

        Returns
        -------
        pd.DataFrame
            有效前沿数据
        """
        n_assets = returns.shape[1]
        results = []
        
        for _ in range(num_portfolios):
            # 随机生成权重
            if short_selling:
                weights = np.random.random(n_assets) * 2 - 1  # [-1, 1]
                weights = weights / np.sum(np.abs(weights))  # L1归一化
            else:
                weights = np.random.random(n_assets)
                weights = weights / weights.sum()  # 归一化
                
            # 计算投资组合指标
            metrics = self.calculate_portfolio_metrics(returns, weights)
            
            results.append({
                'weights': weights,
                'return': metrics['annual_return'],
                'volatility': metrics['annual_volatility'],
                'sharpe': metrics['sharpe_ratio']
            })
            
        return pd.DataFrame(results)
        
    def black_litterman(self, returns: pd.DataFrame,
                       market_caps: Optional[Dict[str, float]] = None,
                       views: Optional[Dict[str, float]] = None,
                       view_confidences: Optional[Dict[str, float]] = None,
                       tau: float = 0.025) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Black-Litterman模型优化

        Parameters
        ----------
        returns : pd.DataFrame
            资产收益率数据
        market_caps : Optional[Dict[str, float]]
            市值权重
        views : Optional[Dict[str, float]]
            观点（预期超额收益）
        view_confidences : Optional[Dict[str, float]]
            观点置信度
        tau : float
            不确定性参数

        Returns
        -------
        Tuple[np.ndarray, Dict[str, float]]
            最优权重和投资组合指标
        """
        try:
            import numpy.linalg as la
            
            n_assets = returns.shape[1]
            asset_names = returns.columns.tolist()
            
            # 默认市值权重（等权重）
            if market_caps is None:
                market_weights = np.ones(n_assets) / n_assets
            else:
                market_weights = np.array([market_caps.get(name, 0) for name in asset_names])
                market_weights = market_weights / market_weights.sum()
                
            # 计算历史协方差矩阵
            cov_matrix = returns.cov() * 252
            
            # 计算隐含均衡收益
            delta = 2.5  # 风险厌恶系数
            implied_returns = delta * cov_matrix.dot(market_weights)
            
            # 如果没有观点，返回市场权重
            if views is None or len(views) == 0:
                return market_weights, self.calculate_portfolio_metrics(returns, market_weights)
                
            # 构建观点矩阵
            m = len(views)  # 观点数量
            P = np.zeros((m, n_assets))  # 观点矩阵
            Q = np.zeros(m)  # 观点收益向量
            Omega = np.zeros((m, m))  # 观点不确定性矩阵
            
            for i, (asset, view_return) in enumerate(views.items()):
                if asset in asset_names:
                    j = asset_names.index(asset)
                    P[i, j] = 1
                    Q[i] = view_return
                    
                    # 设置观点置信度
                    if view_confidences and asset in view_confidences:
                        confidence = view_confidences[asset]
                    else:
                        confidence = 0.5  # 默认置信度
                        
                    Omega[i, i] = confidence * tau * cov_matrix.iloc[j, j]
                    
            # Black-Litterman公式
            try:
                # 计算后验收益
                tau_cov = tau * cov_matrix
                M1 = la.inv(la.inv(tau_cov) + P.T.dot(la.inv(Omega)).dot(P))
                M2 = la.inv(tau_cov).dot(implied_returns) + P.T.dot(la.inv(Omega)).dot(Q)
                posterior_returns = M1.dot(M2)
                
                # 计算后验协方差
                posterior_cov = cov_matrix + M1
                
                # 使用后验收益和协方差进行均值-方差优化
                def negative_sharpe(weights):
                    port_return = weights.dot(posterior_returns)
                    port_vol = np.sqrt(weights.dot(posterior_cov).dot(weights))
                    sharpe = (port_return - self.risk_free_rate) / port_vol if port_vol > 0 else 0
                    return -sharpe
                    
                # 约束条件
                constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
                bounds = [(0, 1) for _ in range(n_assets)]
                
                # 优化
                from scipy.optimize import minimize
                result = minimize(
                    negative_sharpe,
                    market_weights,
                    method='SLSQP',
                    bounds=bounds,
                    constraints=constraints
                )
                
                if result.success:
                    optimal_weights = result.x
                    metrics = self.calculate_portfolio_metrics(returns, optimal_weights)
                    return optimal_weights, metrics
                    
            except la.LinAlgError:
                logger.warning("矩阵求逆失败，使用市场权重")
                
        except Exception as e:
            logger.error(f"Black-Litterman优化失败: {e}")
            
        # 失败时返回市场权重
        return market_weights, self.calculate_portfolio_metrics(returns, market_weights)
        
    def risk_parity(self, returns: pd.DataFrame,
                   target_risk: float = 0.15) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        风险平价优化

        Parameters
        ----------
        returns : pd.DataFrame
            资产收益率数据
        target_risk : float
            目标风险水平

        Returns
        -------
        Tuple[np.ndarray, Dict[str, float]]
            最优权重和投资组合指标
        """
        try:
            from scipy.optimize import minimize
            
            n_assets = returns.shape[1]
            cov_matrix = returns.cov() * 252
            
            # 定义目标函数（风险贡献度差异）
            def risk_parity_error(weights):
                portfolio_risk = np.sqrt(weights.dot(cov_matrix).dot(weights))
                marginal_risk = cov_matrix.dot(weights) / portfolio_risk
                risk_contributions = weights * marginal_risk
                
                # 计算风险贡献度差异
                target_contributions = portfolio_risk / n_assets
                error = np.sum((risk_contributions - target_contributions) ** 2)
                return error
                
            # 约束条件
            constraints = [
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},  # 权重和为1
                {'type': 'ineq', 'fun': lambda x: x}  # 权重非负
            ]
            
            # 初始权重
            initial_weights = np.ones(n_assets) / n_assets
            
            # 优化
            result = minimize(
                risk_parity_error,
                initial_weights,
                method='SLSQP',
                constraints=constraints,
                options={'maxiter': 1000}
            )
            
            if result.success:
                optimal_weights = result.x
                
                # 缩放以达到目标风险
                current_risk = np.sqrt(optimal_weights.dot(cov_matrix).dot(optimal_weights))
                if current_risk > 0:
                    optimal_weights = optimal_weights * (target_risk / current_risk)
                    
                metrics = self.calculate_portfolio_metrics(returns, optimal_weights)
                return optimal_weights, metrics
            else:
                logger.warning("风险平价优化失败，使用等权重")
                return initial_weights, self.calculate_portfolio_metrics(returns, initial_weights)
                
        except Exception as e:
            logger.error(f"风险平价优化失败: {e}")
            n_assets = returns.shape[1]
            weights = np.ones(n_assets) / n_assets
            return weights, self.calculate_portfolio_metrics(returns, weights)


def main():
    """测试投资组合优化器"""
    # 创建示例数据
    dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
    np.random.seed(42)
    
    # 创建3只资产的收益率数据
    returns_data = pd.DataFrame({
        'Asset1': np.random.normal(0.0005, 0.02, len(dates)),
        'Asset2': np.random.normal(0.0003, 0.015, len(dates)),
        'Asset3': np.random.normal(0.0007, 0.025, len(dates))
    }, index=dates)
    
    print(f"收益率数据形状: {returns_data.shape}")
    print(f"平均收益率:\n{returns_data.mean() * 252}")
    print(f"年化波动率:\n{returns_data.std() * np.sqrt(252)}")
    
    # 初始化优化器
    optimizer = PortfolioOptimizer(risk_free_rate=0.03)
    
    # 计算等权重组合指标
    equal_metrics = optimizer.calculate_portfolio_metrics(returns_data)
    print(f"\n等权重组合指标:")
    print(f"年化收益: {equal_metrics['annual_return']:.2%}")
    print(f"年化波动: {equal_metrics['annual_volatility']:.2%}")
    print(f"夏普比率: {equal_metrics['sharpe_ratio']:.2f}")
    print(f"最大回撤: {equal_metrics['max_drawdown']:.2%}")
    
    # 最大化夏普比率优化
    print(f"\n最大化夏普比率优化:")
    sharpe_weights, sharpe_metrics = optimizer.optimize_max_sharpe(returns_data)
    print(f"最优权重: {sharpe_weights}")
    print(f"年化收益: {sharpe_metrics['annual_return']:.2%}")
    print(f"夏普比率: {sharpe_metrics['sharpe_ratio']:.2f}")
    
    # 最小化方差优化
    print(f"\n最小化方差优化:")
    minvar_weights, minvar_metrics = optimizer.optimize_min_variance(returns_data)
    print(f"最优权重: {minvar_weights}")
    print(f"年化波动: {minvar_metrics['annual_volatility']:.2%}")
    print(f"夏普比率: {minvar_metrics['sharpe_ratio']:.2f}")
    
    # 计算有效前沿
    print(f"\n计算有效前沿...")
    frontier = optimizer.efficient_frontier(returns_data, num_portfolios=50)
    print(f"有效前沿包含 {len(frontier)} 个投资组合")
    print(f"最高夏普比率: {frontier['sharpe'].max():.2f}")
    print(f"最低波动率: {frontier['volatility'].min():.2%}")
    
    # 风险平价优化
    print(f"\n风险平价优化:")
    rp_weights, rp_metrics = optimizer.risk_parity(returns_data)
    print(f"最优权重: {rp_weights}")
    print(f"年化收益: {rp_metrics['annual_return']:.2%}")
    print(f"年化波动: {rp_metrics['annual_volatility']:.2%}")


if __name__ == '__main__':
    main()