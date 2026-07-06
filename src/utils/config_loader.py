import os
import yaml
import json
from typing import Dict, Any, Optional
from dotenv import load_dotenv
from loguru import logger


class ConfigLoader:
    """配置加载器"""
    
    def __init__(self, config_dir: str = 'config', env_file: str = '.env'):
        """
        初始化配置加载器
        
        Parameters
        ----------
        config_dir : str
            配置目录
        env_file : str
            环境变量文件
        """
        self.config_dir = config_dir
        self.env_file = env_file
        
        # 加载环境变量
        self._load_env()
        
        # 加载配置文件
        self.settings = self._load_settings()
        self.strategies = self._load_strategies()
        
    def _load_env(self):
        """加载环境变量"""
        if os.path.exists(self.env_file):
            load_dotenv(self.env_file)
            logger.info(f"已加载环境变量文件: {self.env_file}")
        else:
            logger.warning(f"环境变量文件不存在: {self.env_file}")
            
    def _load_settings(self) -> Dict[str, Any]:
        """加载设置配置"""
        settings_file = os.path.join(self.config_dir, 'settings.yaml')
        
        if os.path.exists(settings_file):
            try:
                with open(settings_file, 'r', encoding='utf-8') as f:
                    settings = yaml.safe_load(f)
                logger.info(f"已加载设置文件: {settings_file}")
                return settings or {}
            except Exception as e:
                logger.error(f"加载设置文件失败: {e}")
        else:
            logger.warning(f"设置文件不存在: {settings_file}")
            
        return {}
        
    def _load_strategies(self) -> Dict[str, Any]:
        """加载策略配置"""
        strategies_file = os.path.join(self.config_dir, 'strategies.yaml')
        
        if os.path.exists(strategies_file):
            try:
                with open(strategies_file, 'r', encoding='utf-8') as f:
                    strategies = yaml.safe_load(f)
                logger.info(f"已加载策略文件: {strategies_file}")
                return strategies or {}
            except Exception as e:
                logger.error(f"加载策略文件失败: {e}")
        else:
            logger.warning(f"策略文件不存在: {strategies_file}")
            
        return {}
        
    def get_setting(self, key: str, default: Any = None) -> Any:
        """
        获取设置值
        
        Parameters
        ----------
        key : str
            键，支持点分隔符，如 'data.default_source'
        default : Any
            默认值
            
        Returns
        -------
        Any
            设置值
        """
        try:
            value = self.settings
            for k in key.split('.'):
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
            
    def get_strategy_config(self, strategy_name: str) -> Dict[str, Any]:
        """
        获取策略配置
        
        Parameters
        ----------
        strategy_name : str
            策略名称
            
        Returns
        -------
        Dict[str, Any]
            策略配置
        """
        return self.strategies.get(strategy_name, {})
        
    def get_env(self, key: str, default: Any = None) -> Any:
        """
        获取环境变量
        
        Parameters
        ----------
        key : str
            环境变量名
        default : Any
            默认值
            
        Returns
        -------
        Any
            环境变量值
        """
        return os.getenv(key, default)
        
    def update_setting(self, key: str, value: Any):
        """
        更新设置值
        
        Parameters
        ----------
        key : str
            键
        value : Any
            值
        """
        try:
            keys = key.split('.')
            target = self.settings
            
            for k in keys[:-1]:
                if k not in target:
                    target[k] = {}
                target = target[k]
                
            target[keys[-1]] = value
            
            # 保存到文件
            self._save_settings()
            
            logger.info(f"设置已更新: {key} = {value}")
            
        except Exception as e:
            logger.error(f"更新设置失败: {e}")
            
    def _save_settings(self):
        """保存设置到文件"""
        settings_file = os.path.join(self.config_dir, 'settings.yaml')
        
        try:
            with open(settings_file, 'w', encoding='utf-8') as f:
                yaml.dump(self.settings, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:
            logger.error(f"保存设置文件失败: {e}")
            
    def save_config_template(self, output_dir: str = '.'):
        """
        保存配置模板
        
        Parameters
        ----------
        output_dir : str
            输出目录
        """
        # 创建配置目录
        config_dir = os.path.join(output_dir, 'config')
        if not os.path.exists(config_dir):
            os.makedirs(config_dir)
            
        # 保存设置模板
        settings_template = {
            'data': {
                'default_source': 'akshare',
                'cache_enabled': True,
                'cache_dir': 'data/cache',
                'update_frequency': 'daily'
            },
            'backtest': {
                'initial_cash': 100000,
                'commission': 0.0003,
                'slippage': 0.0001,
                'benchmark': '000300.SH',
                'start_date': '2020-01-01',
                'end_date': '2023-12-31'
            },
            'risk': {
                'max_position_size': 0.1,
                'max_portfolio_risk': 0.2,
                'stop_loss': 0.1,
                'take_profit': 0.2
            },
            'trading': {
                'simulate': True,
                'broker': 'simulation',
                'market_time': '09:30-11:30,13:00-15:00'
            },
            'logging': {
                'level': 'INFO',
                'file': 'logs/quant.log',
                'rotation': '10 MB',
                'retention': '30 days'
            },
            'visualization': {
                'style': 'seaborn',
                'figsize': [12, 6],
                'dpi': 100
            }
        }
        
        settings_file = os.path.join(config_dir, 'settings.yaml')
        with open(settings_file, 'w', encoding='utf-8') as f:
            yaml.dump(settings_template, f, default_flow_style=False, allow_unicode=True)
            
        # 保存策略模板
        strategies_template = {
            'moving_average_cross': {
                'enabled': True,
                'short_window': 10,
                'long_window': 30,
                'buy_threshold': 0.01,
                'sell_threshold': -0.01
            },
            'bollinger_bands': {
                'enabled': True,
                'window': 20,
                'num_std': 2,
                'entry_zscore': -2.0,
                'exit_zscore': 0.0
            },
            'rsi_strategy': {
                'enabled': True,
                'window': 14,
                'oversold': 30,
                'overbought': 70
            },
            'macd_strategy': {
                'enabled': True,
                'fast_period': 12,
                'slow_period': 26,
                'signal_period': 9
            }
        }
        
        strategies_file = os.path.join(config_dir, 'strategies.yaml')
        with open(strategies_file, 'w', encoding='utf-8') as f:
            yaml.dump(strategies_template, f, default_flow_style=False, allow_unicode=True)
            
        # 保存环境变量模板
        env_template = """# 数据源API密钥
TUSHARE_TOKEN=your_tushare_token
AKSHARE_TOKEN=optional
YFINANCE_TOKEN=optional

# 交易API密钥（实盘用）
BROKER_API_KEY=your_broker_api_key
BROKER_SECRET_KEY=your_broker_secret_key

# 数据库配置
DB_HOST=localhost
DB_PORT=5432
DB_NAME=quant
DB_USER=postgres
DB_PASSWORD=postgres

# 日志级别
LOG_LEVEL=INFO
"""
        
        env_file = os.path.join(output_dir, '.env.example')
        with open(env_file, 'w', encoding='utf-8') as f:
            f.write(env_template)
            
        logger.info(f"配置模板已保存到: {output_dir}")
        
    def validate_config(self) -> Dict[str, Any]:
        """
        验证配置
        
        Returns
        -------
        Dict[str, Any]
            验证结果
        """
        results = {
            'valid': True,
            'errors': [],
            'warnings': []
        }
        
        # 检查必要设置
        required_settings = [
            'data.default_source',
            'backtest.initial_cash',
            'backtest.commission'
        ]
        
        for setting in required_settings:
            if self.get_setting(setting) is None:
                results['valid'] = False
                results['errors'].append(f"缺少必要设置: {setting}")
                
        # 检查环境变量（可选）
        optional_env_vars = ['TUSHARE_TOKEN']
        for env_var in optional_env_vars:
            if not self.get_env(env_var):
                results['warnings'].append(f"未设置环境变量: {env_var}")
                
        # 检查数据目录
        data_dir = self.get_setting('data.cache_dir', 'data/cache')
        if not os.path.exists(data_dir):
            results['warnings'].append(f"数据目录不存在: {data_dir}")
            
        # 检查日志目录
        log_file = self.get_setting('logging.file', 'logs/quant.log')
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            results['warnings'].append(f"日志目录不存在: {log_dir}")
            
        return results


def main():
    """测试配置加载器"""
    # 创建配置加载器
    config = ConfigLoader()
    
    # 获取设置
    default_source = config.get_setting('data.default_source')
    initial_cash = config.get_setting('backtest.initial_cash')
    
    print(f"默认数据源: {default_source}")
    print(f"初始资金: {initial_cash}")
    
    # 获取策略配置
    ma_config = config.get_strategy_config('moving_average_cross')
    print(f"移动平均线策略配置: {ma_config}")
    
    # 获取环境变量
    tushare_token = config.get_env('TUSHARE_TOKEN')
    print(f"Tushare Token: {tushare_token}")
    
    # 验证配置
    validation = config.validate_config()
    print(f"配置验证结果: {'有效' if validation['valid'] else '无效'}")
    
    if validation['errors']:
        print("错误:")
        for error in validation['errors']:
            print(f"  - {error}")
            
    if validation['warnings']:
        print("警告:")
        for warning in validation['warnings']:
            print(f"  - {warning}")
            
    # 保存配置模板
    config.save_config_template('config_template')
    print("配置模板已保存到 'config_template' 目录")


if __name__ == '__main__':
    main()