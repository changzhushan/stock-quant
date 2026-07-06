#!/usr/bin/env python3
"""
推荐生成器

生成每周股票推荐报告
包含推荐理由、风险提示、配置建议等
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from loguru import logger
from datetime import datetime, timedelta
import json
import os

from .stock_screener import StockScreener


class RecommendationGenerator:
    """推荐生成器"""
    
    def __init__(self, 
                 output_dir: str = 'data/recommendations',
                 screener: Optional[StockScreener] = None):
        """
        初始化推荐生成器
        
        Parameters
        ----------
        output_dir : str
            输出目录
        screener : Optional[StockScreener]
            股票筛选器实例，如果为None则创建新的
        """
        self.output_dir = output_dir
        self.screener = screener or StockScreener()
        
        # 创建输出目录
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def generate_weekly_recommendation(self,
                                      market: str = 'A',
                                      top_n: int = 10,
                                      use_fundamentals: bool = False,
                                      generate_report: bool = True) -> Dict[str, Any]:
        """
        生成每周推荐
        
        Parameters
        ----------
        market : str
            市场类型
        top_n : int
            推荐股票数量
        use_fundamentals : bool
            是否使用基本面数据
        generate_report : bool
            是否生成报告文件
            
        Returns
        -------
        Dict[str, Any]
            推荐结果，包含推荐股票、市场分析、风险提示等
        """
        logger.info("开始生成每周推荐...")
        
        # 获取当前日期
        current_date = datetime.now()
        week_number = current_date.isocalendar()[1]
        year = current_date.year
        
        # 运行筛选器
        recommended_stocks = self.screener.comprehensive_screening(
            market=market,
            top_n=top_n,
            use_fundamentals=use_fundamentals
        )
        
        # 获取市场状态
        market_status = self._analyze_market_status()
        
        # 生成推荐理由
        recommendations = []
        if not recommended_stocks.empty:
            for _, stock in recommended_stocks.iterrows():
                recommendation = self._generate_stock_recommendation(stock)
                recommendations.append(recommendation)
        
        # 生成投资组合建议
        portfolio_suggestion = self._generate_portfolio_suggestion(recommendations)
        
        # 生成风险提示
        risk_warnings = self._generate_risk_warnings(market_status, recommendations)
        
        # 组装结果
        result = {
            'generation_date': current_date.strftime('%Y-%m-%d %H:%M:%S'),
            'week': f'{year}-W{week_number}',
            'market_status': market_status,
            'recommended_stocks': recommendations,
            'portfolio_suggestion': portfolio_suggestion,
            'risk_warnings': risk_warnings,
            'summary': self._generate_summary(recommendations, market_status)
        }
        
        # 生成报告文件
        if generate_report:
            self._save_recommendation_report(result)
        
        logger.info("每周推荐生成完成")
        return result
    
    def _analyze_market_status(self) -> Dict[str, Any]:
        """
        分析市场状态
        
        Returns
        -------
        Dict[str, Any]
            市场状态分析
        """
        try:
            # 获取主要指数数据
            indices = {
                '上证指数': '000001',
                '深证成指': '399001',
                '创业板指': '399006',
                '沪深300': '000300'
            }
            
            market_status = {
                'overall_trend': 'neutral',  # bullish, bearish, neutral
                'volatility': 'medium',  # low, medium, high
                'sentiment': 'neutral',  # optimistic, cautious, pessimistic
                'indices': {}
            }
            
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
            
            for name, code in indices.items():
                try:
                    data = self.screener.fetcher.get_index_data(
                        index_code=code,
                        start_date=start_date,
                        end_date=end_date
                    )
                    
                    if not data.empty and len(data) >= 5:
                        # 计算近期表现
                        recent_return = data['close'].pct_change(5).iloc[-1] if len(data) >= 5 else 0
                        volatility = data['close'].pct_change().std()
                        
                        market_status['indices'][name] = {
                            'current': data['close'].iloc[-1] if len(data) > 0 else 0,
                            'recent_return': recent_return,
                            'volatility': volatility,
                            'trend': 'up' if recent_return > 0.01 else 'down' if recent_return < -0.01 else 'flat'
                        }
                except Exception as e:
                    logger.warning(f"获取指数 {name} 数据失败: {e}")
            
            # 判断整体趋势
            if market_status['indices']:
                positive_count = sum(1 for idx in market_status['indices'].values() 
                                   if idx.get('trend') == 'up')
                total_count = len(market_status['indices'])
                
                if positive_count / total_count >= 0.75:
                    market_status['overall_trend'] = 'bullish'
                    market_status['sentiment'] = 'optimistic'
                elif positive_count / total_count <= 0.25:
                    market_status['overall_trend'] = 'bearish'
                    market_status['sentiment'] = 'cautious'
                else:
                    market_status['overall_trend'] = 'neutral'
                    market_status['sentiment'] = 'neutral'
            
            return market_status
            
        except Exception as e:
            logger.error(f"分析市场状态失败: {e}")
            return {
                'overall_trend': 'neutral',
                'volatility': 'medium',
                'sentiment': 'neutral',
                'indices': {}
            }
    
    def _generate_stock_recommendation(self, stock_data: pd.Series) -> Dict[str, Any]:
        """
        生成个股推荐理由
        
        Parameters
        ----------
        stock_data : pd.Series
            股票数据
            
        Returns
        -------
        Dict[str, Any]
            个股推荐信息
        """
        symbol = stock_data['symbol']
        
        # 根据指标生成推荐理由
        reasons = []
        
        # RSI理由
        if 'rsi' in stock_data and not pd.isna(stock_data['rsi']):
            rsi = stock_data['rsi']
            if 30 <= rsi <= 50:
                reasons.append(f"RSI({rsi:.1f})处于低位，可能存在超卖反弹机会")
            elif 50 <= rsi <= 70:
                reasons.append(f"RSI({rsi:.1f})处于健康区间，显示适度强势")
        
        # 动量理由
        if 'momentum_20' in stock_data and not pd.isna(stock_data['momentum_20']):
            momentum = stock_data['momentum_20']
            if momentum > 0.05:
                reasons.append(f"近期动量强劲，20日收益率{momentum:.2%}")
            elif momentum > 0:
                reasons.append(f"维持正向动量，20日收益率{momentum:.2%}")
        
        # 趋势理由
        if 'ma5' in stock_data and 'ma20' in stock_data:
            if not pd.isna(stock_data['ma5']) and not pd.isna(stock_data['ma20']):
                ma5 = stock_data['ma5']
                ma20 = stock_data['ma20']
                if ma5 > ma20:
                    reasons.append(f"短期均线({ma5:.2f})高于长期均线({ma20:.2f})，显示上升趋势")
        
        # 基本面理由
        if 'pe' in stock_data and not pd.isna(stock_data['pe']):
            pe = stock_data['pe']
            if pe < 15:
                reasons.append(f"市盈率({pe:.1f})较低，估值具备吸引力")
        
        if 'roe' in stock_data and not pd.isna(stock_data['roe']):
            roe = stock_data['roe']
            if roe > 0.15:
                reasons.append(f"净资产收益率({roe:.2%})较高，盈利能力较强")
        
        # 如果没有具体理由，使用通用理由
        if not reasons:
            reasons.append("综合技术指标表现良好，具备投资价值")
        
        # 生成操作建议
        action = self._generate_action_suggestion(stock_data)
        
        # 风险等级
        risk_level = self._assess_risk_level(stock_data)
        
        return {
            'symbol': symbol,
            'name': self._get_stock_name(symbol),
            'price': stock_data.get('price', 0),
            'score': stock_data.get('combined_score', 0),
            'reasons': reasons,
            'action': action,
            'risk_level': risk_level,
            'suggested_position': self._calculate_suggested_position(stock_data)
        }
    
    def _get_stock_name(self, symbol: str) -> str:
        """获取股票名称"""
        try:
            # 这里可以调用数据获取器获取股票名称
            # 暂时返回代码
            return symbol
        except:
            return symbol
    
    def _generate_action_suggestion(self, stock_data: pd.Series) -> str:
        """生成操作建议"""
        score = stock_data.get('combined_score', 0)
        
        if score >= 80:
            return "强烈建议关注，可考虑分批建仓"
        elif score >= 60:
            return "建议关注，可小仓位试探"
        elif score >= 40:
            return "保持关注，等待更好入场时机"
        else:
            return "观望为主"
    
    def _assess_risk_level(self, stock_data: pd.Series) -> str:
        """评估风险等级"""
        score = stock_data.get('combined_score', 0)
        
        if score >= 80:
            return "低风险"
        elif score >= 60:
            return "中低风险"
        elif score >= 40:
            return "中等风险"
        elif score >= 20:
            return "中高风险"
        else:
            return "高风险"
    
    def _calculate_suggested_position(self, stock_data: pd.Series) -> float:
        """计算建议仓位比例（占总投资比例）"""
        score = stock_data.get('combined_score', 0)
        
        # 根据得分计算仓位比例（0-20%）
        if score >= 80:
            return 0.15  # 15%
        elif score >= 70:
            return 0.10  # 10%
        elif score >= 60:
            return 0.07  # 7%
        elif score >= 50:
            return 0.05  # 5%
        else:
            return 0.03  # 3%
    
    def _generate_portfolio_suggestion(self, recommendations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        生成投资组合建议
        
        Parameters
        ----------
        recommendations : List[Dict[str, Any]]
            推荐股票列表
            
        Returns
        -------
        Dict[str, Any]
            投资组合建议
        """
        if not recommendations:
            return {
                'total_position': 0,
                'stock_count': 0,
                'suggestions': []
            }
        
        # 计算总建议仓位
        total_position = sum(rec.get('suggested_position', 0) for rec in recommendations)
        
        # 按行业分散建议（这里简化处理，实际应该按行业分类）
        suggestions = [
            "建议将总仓位控制在70%以内，保留30%现金应对市场波动",
            "优先配置得分较高的前3-5只股票",
            "建议分批建仓，避免一次性投入",
            "设置止损位（如-8%到-10%）控制风险"
        ]
        
        # 根据市场状态调整建议
        market_status = self._analyze_market_status()
        if market_status.get('overall_trend') == 'bearish':
            suggestions.append("市场趋势偏弱，建议降低总体仓位至50%以下")
        elif market_status.get('overall_trend') == 'bullish':
            suggestions.append("市场趋势向好，可适当提高仓位至80%左右")
        
        return {
            'total_position': total_position,
            'stock_count': len(recommendations),
            'suggestions': suggestions
        }
    
    def _generate_risk_warnings(self, 
                               market_status: Dict[str, Any],
                               recommendations: List[Dict[str, Any]]) -> List[str]:
        """
        生成风险提示
        
        Parameters
        ----------
        market_status : Dict[str, Any]
            市场状态
        recommendations : List[Dict[str, Any]
            推荐股票列表
            
        Returns
        -------
        List[str]
            风险提示列表
        """
        warnings = [
            "股市有风险，投资需谨慎",
            "本推荐仅供参考，不构成投资建议",
            "过往表现不代表未来收益"
        ]
        
        # 根据市场状态添加警告
        if market_status.get('overall_trend') == 'bearish':
            warnings.append("当前市场趋势偏弱，请注意控制风险")
        
        if market_status.get('volatility') == 'high':
            warnings.append("市场波动性较高，建议降低仓位")
        
        # 根据推荐股票添加警告
        if recommendations:
            high_risk_count = sum(1 for rec in recommendations if rec.get('risk_level') in ['高风险', '中高风险'])
            if high_risk_count > 0:
                warnings.append(f"本期推荐包含{high_risk_count}只中高风险股票，请谨慎对待")
        
        return warnings
    
    def _generate_summary(self, 
                         recommendations: List[Dict[str, Any]],
                         market_status: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成报告摘要
        
        Parameters
        ----------
        recommendations : List[Dict[str, Any]]
            推荐股票列表
        market_status : Dict[str, Any]
            市场状态
            
        Returns
        -------
        Dict[str, Any]
            报告摘要
        """
        if not recommendations:
            return {
                'overview': '本期未筛选出符合条件的推荐股票',
                'market_outlook': '建议观望',
                'key_points': []
            }
        
        # 计算平均得分
        avg_score = np.mean([rec.get('score', 0) for rec in recommendations])
        
        # 生成概述
        overview = f"本期共推荐{len(recommendations)}只股票，平均得分{avg_score:.1f}分"
        
        # 市场展望
        trend = market_status.get('overall_trend', 'neutral')
        if trend == 'bullish':
            market_outlook = '市场整体趋势向好，具备结构性机会'
        elif trend == 'bearish':
            market_outlook = '市场面临调整压力，建议谨慎操作'
        else:
            market_outlook = '市场震荡整理，建议精选个股'
        
        # 关键点
        key_points = [
            f"得分最高股票: {recommendations[0]['symbol']} ({recommendations[0]['score']:.1f}分)",
            f"平均建议仓位: {sum(rec.get('suggested_position', 0) for rec in recommendations)/len(recommendations):.1%}"
        ]
        
        # 添加风险提示
        risk_counts = {}
        for rec in recommendations:
            risk_level = rec.get('risk_level', '中等风险')
            risk_counts[risk_level] = risk_counts.get(risk_level, 0) + 1
        
        if risk_counts:
            risk_summary = ', '.join([f"{level}{count}只" for level, count in risk_counts.items()])
            key_points.append(f"风险分布: {risk_summary}")
        
        return {
            'overview': overview,
            'market_outlook': market_outlook,
            'key_points': key_points
        }
    
    def _save_recommendation_report(self, result: Dict[str, Any]):
        """保存推荐报告"""
        try:
            # 生成文件名
            week_str = result['week']
            date_str = datetime.now().strftime('%Y%m%d')
            filename = f"weekly_recommendation_{week_str}_{date_str}"
            
            # 保存JSON格式
            json_file = os.path.join(self.output_dir, f"{filename}.json")
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2, default=str)
            
            # 保存文本格式
            txt_file = os.path.join(self.output_dir, f"{filename}.txt")
            self._save_text_report(result, txt_file)
            
            # 保存CSV格式（仅股票数据）
            if result['recommended_stocks']:
                csv_file = os.path.join(self.output_dir, f"{filename}.csv")
                stocks_df = pd.DataFrame(result['recommended_stocks'])
                stocks_df.to_csv(csv_file, index=False, encoding='utf-8-sig')
            
            logger.info(f"推荐报告已保存至: {self.output_dir}")
            
        except Exception as e:
            logger.error(f"保存推荐报告失败: {e}")
    
    def _save_text_report(self, result: Dict[str, Any], filepath: str):
        """保存文本格式报告"""
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write(f"每周股票推荐报告\n")
            f.write(f"生成时间: {result['generation_date']}\n")
            f.write(f"周期: {result['week']}\n")
            f.write("=" * 60 + "\n\n")
            
            # 市场状态
            f.write("一、市场状态分析\n")
            f.write("-" * 40 + "\n")
            market = result['market_status']
            f.write(f"整体趋势: {market.get('overall_trend', '未知')}\n")
            f.write(f"市场情绪: {market.get('sentiment', '未知')}\n")
            f.write(f"波动性: {market.get('volatility', '未知')}\n\n")
            
            # 指数表现
            if market.get('indices'):
                f.write("主要指数表现:\n")
                for idx_name, idx_data in market['indices'].items():
                    f.write(f"  {idx_name}: {idx_data.get('current', 0):.2f} ")
                    f.write(f"(近期涨跌: {idx_data.get('recent_return', 0):.2%})\n")
            f.write("\n")
            
            # 推荐股票
            f.write("二、本周推荐股票\n")
            f.write("-" * 40 + "\n")
            
            if not result['recommended_stocks']:
                f.write("本期未筛选出符合条件的推荐股票\n")
            else:
                for i, stock in enumerate(result['recommended_stocks'], 1):
                    f.write(f"\n{i}. {stock['symbol']} ({stock.get('name', '')})\n")
                    f.write(f"   当前价格: {stock.get('price', 0):.2f}元\n")
                    f.write(f"   综合得分: {stock.get('score', 0):.1f}/100\n")
                    f.write(f"   风险等级: {stock.get('risk_level', '未知')}\n")
                    f.write(f"   建议仓位: {stock.get('suggested_position', 0):.1%}\n")
                    f.write(f"   操作建议: {stock.get('action', '')}\n")
                    f.write(f"   推荐理由:\n")
                    for reason in stock.get('reasons', []):
                        f.write(f"     - {reason}\n")
            
            f.write("\n")
            
            # 投资组合建议
            f.write("三、投资组合建议\n")
            f.write("-" * 40 + "\n")
            portfolio = result['portfolio_suggestion']
            f.write(f"推荐股票数量: {portfolio.get('stock_count', 0)}只\n")
            f.write(f"总建议仓位: {portfolio.get('total_position', 0):.1%}\n")
            f.write("具体建议:\n")
            for suggestion in portfolio.get('suggestions', []):
                f.write(f"  • {suggestion}\n")
            
            f.write("\n")
            
            # 风险提示
            f.write("四、风险提示\n")
            f.write("-" * 40 + "\n")
            for warning in result.get('risk_warnings', []):
                f.write(f"• {warning}\n")
            
            f.write("\n")
            
            # 总结
            f.write("五、报告总结\n")
            f.write("-" * 40 + "\n")
            summary = result.get('summary', {})
            f.write(f"{summary.get('overview', '')}\n")
            f.write(f"市场展望: {summary.get('market_outlook', '')}\n")
            f.write("关键要点:\n")
            for point in summary.get('key_points', []):
                f.write(f"  • {point}\n")
            
            f.write("\n" + "=" * 60 + "\n")
            f.write("报告生成完成\n")
            f.write("=" * 60 + "\n")


def main():
    """测试推荐生成器"""
    generator = RecommendationGenerator()
    
    print("=" * 60)
    print("推荐生成器测试")
    print("=" * 60)
    
    # 生成每周推荐（由于网络限制，不使用基本面数据）
    print("\n生成每周推荐报告...")
    result = generator.generate_weekly_recommendation(
        market='A',
        top_n=5,
        use_fundamentals=False,
        generate_report=True
    )
    
    # 打印摘要
    if result:
        print(f"\n报告生成时间: {result['generation_date']}")
        print(f"周期: {result['week']}")
        
        market_status = result['market_status']
        print(f"\n市场状态: {market_status.get('overall_trend')} | 情绪: {market_status.get('sentiment')}")
        
        if result['recommended_stocks']:
            print(f"\n推荐股票 ({len(result['recommended_stocks'])}只):")
            for stock in result['recommended_stocks']:
                print(f"  {stock['symbol']}: 得分{stock['score']:.1f}, 风险{stock['risk_level']}, 建议仓位{stock['suggested_position']:.1%}")
        
        summary = result.get('summary', {})
        print(f"\n报告摘要: {summary.get('overview', '')}")
        print(f"市场展望: {summary.get('market_outlook', '')}")
        
        print(f"\n详细报告已保存至: data/recommendations/")
    else:
        print("生成推荐失败")


if __name__ == '__main__':
    main()