"""
配对交易扫描系统 - Streamlit 可视化界面
交互式配对发现、回测和分析
"""

import streamlit as st
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 设置代理
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:8367'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:8367'

import yfinance as yf

# ==================== 页面配置 ====================

st.set_page_config(
    page_title="Pairs Trading Scanner",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== 股票池定义 ====================

@st.cache_data
def get_stock_universes():
    """股票池定义"""
    universes = {
        'Major Banks': [
            'JPM', 'BAC', 'WFC', 'C', 'GS', 'MS', 'USB', 'PNC', 'TFC', 'COF',
            'BK', 'STT', 'SCHW', 'AXP', 'DFS', 'SYF', 'ALLY', 'CFG', 'KEY',
            'FITB', 'HBAN', 'RF', 'MTB', 'ZION'
        ],
        'Insurance': ['BRK.B', 'PGR', 'ALL', 'TRV', 'CB', 'AIG', 'MET', 'PRU', 'AFL', 
                     'HIG', 'L', 'CNA', 'AJG', 'MMC', 'AON'],
        'Mega Tech': ['AAPL', 'MSFT', 'GOOGL', 'GOOG', 'META', 'AMZN', 'NVDA', 'TSLA', 'NFLX'],
        'Semiconductors': ['NVDA', 'AMD', 'INTC', 'QCOM', 'AVGO', 'TXN', 'ADI', 'AMAT', 'LRCX', 
                          'KLAC', 'MCHP', 'NXPI', 'MU', 'SWKS', 'QRVO', 'ON'],
        'Software': ['MSFT', 'ORCL', 'CRM', 'ADBE', 'NOW', 'INTU', 'WDAY', 'TEAM', 'ZM',
                    'DDOG', 'SNOW', 'PLTR', 'CRWD', 'PANW', 'FTNT'],
        'Oil & Gas': ['XOM', 'CVX', 'COP', 'SLB', 'EOG', 'PXD', 'MPC', 'PSX', 'VLO', 'OXY',
                     'HAL', 'DVN', 'FANG', 'HES', 'MRO', 'APA', 'CTRA', 'OVV'],
        'Utilities': ['NEE', 'DUK', 'SO', 'D', 'AEP', 'EXC', 'SRE', 'XEL', 'ED', 'PEG',
                     'ES', 'FE', 'ETR', 'AWK'],
        'Retail': ['WMT', 'AMZN', 'COST', 'HD', 'LOW', 'TGT', 'DG', 'DLTR', 'ROST', 'TJX',
                  'M', 'KSS', 'JWN', 'BBWI', 'BBY'],
        'Consumer Goods': ['PG', 'KO', 'PEP', 'PM', 'MO', 'CL', 'KMB', 'GIS', 'K', 'KHC',
                          'MDLZ', 'HSY', 'CAG', 'CPB'],
        'Pharma': ['JNJ', 'PFE', 'MRK', 'ABBV', 'LLY', 'BMY', 'AMGN', 'GILD', 'BIIB', 'REGN', 'VRTX', 'MRNA'],
        'Medical Devices': ['TMO', 'ABT', 'DHR', 'SYK', 'MDT', 'BSX', 'BDX', 'EW', 'ISRG', 'DXCM', 'ZBH', 'BAX', 'HOLX'],
        'Aerospace': ['BA', 'LMT', 'RTX', 'GD', 'NOC', 'TDG', 'HWM'],
        'Airlines': ['AAL', 'UAL', 'DAL', 'LUV', 'JBLU', 'SAVE', 'ALK'],
        'Telecom': ['T', 'VZ', 'TMUS', 'CMCSA', 'CHTR'],
    }
    return universes

# ==================== 数据下载 ====================

@st.cache_data(ttl=3600)
def download_stocks(tickers, start_date, end_date):
    """下载股票数据（带缓存）"""
    try:
        data = yf.download(
            tickers, 
            start=start_date, 
            end=end_date,
            progress=False,
            group_by='ticker'
        )
        
        prices = pd.DataFrame()
        
        if len(tickers) == 1:
            if 'Adj Close' in data.columns:
                prices[tickers[0]] = data['Adj Close']
            else:
                prices[tickers[0]] = data['Close']
        else:
            for ticker in tickers:
                try:
                    if ticker in data.columns.get_level_values(0):
                        if 'Adj Close' in data[ticker].columns:
                            prices[ticker] = data[ticker]['Adj Close']
                        else:
                            prices[ticker] = data[ticker]['Close']
                except:
                    continue
        
        prices = prices.dropna(axis=1, how='all')
        return prices
        
    except Exception as e:
        st.error(f"Download error: {e}")
        return pd.DataFrame()

# ==================== 配对筛选 ====================

def find_high_correlation_pairs(prices, min_correlation=0.80, min_days=200):
    """查找高相关性配对"""
    pairs = []
    stocks = prices.columns.tolist()
    corr_matrix = prices.corr()
    
    for i, stock1 in enumerate(stocks):
        for j, stock2 in enumerate(stocks):
            if i >= j:
                continue
            
            pair_data = prices[[stock1, stock2]].dropna()
            if len(pair_data) < min_days:
                continue
            
            correlation = corr_matrix.loc[stock1, stock2]
            
            if correlation >= min_correlation:
                spread = pair_data[stock1] / pair_data[stock2]
                spread_std = spread.std()
                spread_mean = spread.mean()
                cv = spread_std / spread_mean
                
                pairs.append({
                    'Stock 1': stock1,
                    'Stock 2': stock2,
                    'Correlation': correlation,
                    'Data Points': len(pair_data),
                    'Spread Mean': spread_mean,
                    'Spread Std': spread_std,
                    'Spread CV': cv,
                })
    
    if len(pairs) > 0:
        pairs_df = pd.DataFrame(pairs)
        pairs_df = pairs_df.sort_values('Correlation', ascending=False)
        return pairs_df
    else:
        return pd.DataFrame()

# ==================== 回测策略 ====================

class TraditionalPairsTrading:
    """传统配对交易策略"""
    
    def __init__(self, prices, stock1, stock2, 
                 z_entry=2.0, z_exit=0.5, lookback=20,
                 initial_capital=100000, transaction_cost=0.001,
                 allow_short=True):
        
        self.prices = prices[[stock1, stock2]].dropna().copy()
        self.stock1 = stock1
        self.stock2 = stock2
        self.z_entry = z_entry
        self.z_exit = z_exit
        self.lookback = lookback
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.allow_short = allow_short
        
        self._calculate_indicators()
        
    def _calculate_indicators(self):
        """计算指标"""
        self.prices['spread'] = self.prices[self.stock1] / self.prices[self.stock2]
        self.prices['spread_mean'] = self.prices['spread'].rolling(window=self.lookback).mean()
        self.prices['spread_std'] = self.prices['spread'].rolling(window=self.lookback).std()
        self.prices['z_score'] = (
            (self.prices['spread'] - self.prices['spread_mean']) / 
            self.prices['spread_std']
        )
        self.prices = self.prices.dropna()
    
    def backtest(self):
        """回测"""
        capital = self.initial_capital
        position = 0  # 0: no position, 1: long spread, -1: short spread
        entry_price = 0
        entry_date = None
        
        trades = []
        equity_curve = [capital]
        
        for i in range(len(self.prices)):
            current = self.prices.iloc[i]
            z_score = current['z_score']
            spread = current['spread']
            date = self.prices.index[i]
            
            if position == 0:
                # 做空spread信号（Z-score > +2σ）
                if z_score > self.z_entry:
                    if self.allow_short:
                        # 允许做空：卖出spread（卖stock1买stock2）
                        position = -1
                        entry_price = spread
                        entry_date = date
                        capital *= (1 - self.transaction_cost)
                    # 否则跳过此信号
                
                # 做多spread信号（Z-score < -2σ）
                elif z_score < -self.z_entry:
                    # 总是允许做多：买入spread（买stock1卖stock2）
                    position = 1
                    entry_price = spread
                    entry_date = date
                    capital *= (1 - self.transaction_cost)
            
            elif position != 0:
                # 平仓条件：Z-score回归到±0.5σ内
                if abs(z_score) < self.z_exit:
                    pnl_ratio = position * (spread - entry_price) / entry_price
                    pnl = capital * pnl_ratio
                    capital += pnl
                    capital *= (1 - self.transaction_cost)
                    
                    trades.append({
                        'Entry Date': entry_date,
                        'Exit Date': date,
                        'Position': 'Long Spread' if position == 1 else 'Short Spread',
                        'P&L': pnl,
                        'P&L %': pnl_ratio * 100,
                        'Days': (date - entry_date).days
                    })
                    
                    position = 0
            
            equity_curve.append(capital)
        
        # 强制平仓未了结的持仓
        if position != 0:
            current = self.prices.iloc[-1]
            spread = current['spread']
            pnl_ratio = position * (spread - entry_price) / entry_price
            pnl = capital * pnl_ratio
            capital += pnl
            capital *= (1 - self.transaction_cost)
        
        results = self._calculate_metrics(trades, equity_curve)
        results['trades'] = trades
        results['equity_curve'] = equity_curve
        results['allow_short'] = self.allow_short
        
        return results
    
    def _calculate_metrics(self, trades, equity_curve):
        """计算指标"""
        results = {
            'Final Capital': equity_curve[-1],
            'Total Return': (equity_curve[-1] - self.initial_capital) / self.initial_capital,
            'Num Trades': len(trades),
        }
        
        if len(trades) > 0:
            trades_df = pd.DataFrame(trades)
            results['Win Rate'] = (trades_df['P&L'] > 0).sum() / len(trades_df)
            results['Avg P&L %'] = trades_df['P&L %'].mean()
            results['Avg Days'] = trades_df['Days'].mean()
            
            equity_series = pd.Series(equity_curve)
            returns = equity_series.pct_change().dropna()
            if returns.std() > 0:
                results['Sharpe Ratio'] = returns.mean() / returns.std() * np.sqrt(252)
            else:
                results['Sharpe Ratio'] = 0
            
            cummax = equity_series.cummax()
            drawdown = (equity_series - cummax) / cummax
            results['Max Drawdown'] = drawdown.min()
        else:
            results['Win Rate'] = 0
            results['Avg P&L %'] = 0
            results['Avg Days'] = 0
            results['Sharpe Ratio'] = 0
            results['Max Drawdown'] = 0
        
        return results

# ==================== Streamlit 界面 ====================

def main():
    # 标题
    st.title("📊 Pairs Trading Scanner (配对交易扫描系统)")
    st.markdown("---")
    
    # 侧边栏
    st.sidebar.title("⚙️ Configuration (配置)")
    
    # 1. 选择模式
    mode = st.sidebar.radio(
        "Select Mode (选择模式)",
        ["🔍 Scan Pairs (扫描配对)", "📈 Test Single Pair (测试单个配对)"]
    )
    
    st.sidebar.markdown("---")
    
    # 2. 数据设置
    st.sidebar.subheader("📅 Data Settings (数据设置)")
    
    end_date = st.sidebar.date_input(
        "End Date (结束日期)",
        value=datetime.now(),
        max_value=datetime.now()
    )
    
    years_back = st.sidebar.slider(
        "Years of Data (数据年限)",
        min_value=1,
        max_value=5,
        value=2
    )
    
    start_date = end_date - timedelta(days=years_back*365)
    
    st.sidebar.markdown("---")
    
    # 3. 策略参数
    st.sidebar.subheader("🎯 Strategy Parameters (策略参数)")
    
    z_entry = st.sidebar.slider(
        "Entry Z-Score (入场阈值)",
        min_value=1.0,
        max_value=3.0,
        value=2.0,
        step=0.1
    )
    
    z_exit = st.sidebar.slider(
        "Exit Z-Score (出场阈值)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1
    )
    
    lookback = st.sidebar.slider(
        "Lookback Window (days) (回看窗口-天数)",
        min_value=10,
        max_value=60,
        value=20,
        step=5
    )
    
    transaction_cost = st.sidebar.slider(
        "Transaction Cost (%) (交易成本-%)",
        min_value=0.0,
        max_value=0.5,
        value=0.1,
        step=0.05
    ) / 100
    
    # 4. 做空设置
    st.sidebar.markdown("---")
    st.sidebar.subheader("📋 Trading Rules (交易规则)")
    
    allow_short = st.sidebar.checkbox(
        "Allow Short Selling (允许做空)",
        value=True,
        help="If disabled, only long positions (buy spread) will be taken when Z-score < -2σ. Short positions (sell spread) will be skipped."
    )
    
    if not allow_short:
        st.sidebar.info("ℹ️ Short selling disabled. Only long spread trades will be executed. (已禁用做空，仅执行做多价差交易)")
    
    # ==================== 模式1: 扫描配对 ====================
    
    if mode == "🔍 Scan Pairs (扫描配对)":
        st.header("🔍 Scan for Best Pairs (扫描最佳配对)")
        
        # 初始化session state
        if 'scan_results' not in st.session_state:
            st.session_state.scan_results = None
        if 'scan_prices' not in st.session_state:
            st.session_state.scan_prices = None
        
        # 选择股票池
        universes = get_stock_universes()
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            selected_sector = st.selectbox(
                "Select Sector (选择行业)",
                options=list(universes.keys()),
                index=0
            )
        
        with col2:
            st.info(f"📌 {len(universes[selected_sector])} stocks in {selected_sector} ({len(universes[selected_sector])}只股票)")
        
        # 筛选参数
        col1, col2 = st.columns(2)
        
        with col1:
            min_correlation = st.slider(
                "Minimum Correlation (最低相关系数)",
                min_value=0.5,
                max_value=0.99,
                value=0.80,
                step=0.05
            )
        
        with col2:
            top_n = st.slider(
                "Number of Pairs to Backtest (回测配对数量)",
                min_value=5,
                max_value=20,
                value=10,
                step=1
            )
        
        # 开始扫描按钮
        if st.button("🚀 Start Scanning (开始扫描)", type="primary"):
            
            tickers = universes[selected_sector]
            
            with st.spinner(f"Downloading data for {len(tickers)} stocks... (正在下载{len(tickers)}只股票数据...)"):
                prices = download_stocks(tickers, start_date, end_date)
            
            if prices.empty:
                st.error("❌ Failed to download data. Check network and proxy settings. (数据下载失败，请检查网络和代理设置)")
                st.session_state.scan_results = None
                st.session_state.scan_prices = None
                st.stop()
            
            st.success(f"✅ Downloaded {len(prices.columns)} stocks, {len(prices)} days (已下载{len(prices.columns)}只股票，{len(prices)}天数据)")
            
            # 保存价格数据到session state
            st.session_state.scan_prices = prices
            
            # 查找配对
            with st.spinner("Finding high correlation pairs... (正在查找高相关性配对...)"):
                pairs_df = find_high_correlation_pairs(prices, min_correlation=min_correlation)
            
            if len(pairs_df) == 0:
                st.warning(f"⚠️ No pairs found with correlation > {min_correlation:.2f} (未找到相关性>{min_correlation:.2f}的配对)")
                st.info("Try lowering the minimum correlation threshold (尝试降低最低相关性阈值)")
                st.session_state.scan_results = None
                st.stop()
            
            st.success(f"✅ Found {len(pairs_df)} pairs (找到{len(pairs_df)}个配对)")
            
            # 显示配对列表
            st.subheader("📋 High Correlation Pairs (高相关性配对列表)")
            
            display_df = pairs_df.copy()
            display_df['Correlation'] = display_df['Correlation'].apply(lambda x: f"{x:.4f}")
            display_df['Spread CV'] = display_df['Spread CV'].apply(lambda x: f"{x:.4f}")
            
            st.dataframe(
                display_df,
                use_container_width=True,
                height=300
            )
            
            # 回测配对
            st.subheader(f"📊 Backtesting Top {min(top_n, len(pairs_df))} Pairs (回测前{min(top_n, len(pairs_df))}个配对)")
            
            # 显示交易规则状态
            if allow_short:
                st.info("📋 Trading Mode: Long & Short (双向交易模式 - 做多和做空)")
            else:
                st.warning("📋 Trading Mode: Long Only (仅做多模式 - 禁用做空)")
            
            results_list = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            pairs_to_test = pairs_df.head(top_n)
            total_pairs = len(pairs_to_test)
            
            for count, (idx, row) in enumerate(pairs_to_test.iterrows(), 1):
                stock1 = row['Stock 1']
                stock2 = row['Stock 2']
                
                status_text.text(f"Testing {stock1}-{stock2}... ({count}/{total_pairs}) (正在测试...)")
                
                try:
                    strategy = TraditionalPairsTrading(
                        prices, stock1, stock2,
                        z_entry=z_entry,
                        z_exit=z_exit,
                        lookback=lookback,
                        transaction_cost=transaction_cost,
                        allow_short=allow_short
                    )
                    
                    result = strategy.backtest()
                    
                    results_list.append({
                        'Stock 1': stock1,
                        'Stock 2': stock2,
                        'Return': result['Total Return'],
                        'Trades': result['Num Trades'],
                        'Win Rate': result['Win Rate'],
                        'Sharpe': result['Sharpe Ratio'],
                        'Max DD': result['Max Drawdown'],
                        'Correlation': row['Correlation']
                    })
                    
                except Exception as e:
                    st.warning(f"Failed to backtest {stock1}-{stock2}: {e} (回测失败)")
                
                progress_bar.progress(count / total_pairs)
            
            status_text.empty()
            progress_bar.empty()
            
            if len(results_list) == 0:
                st.error("No successful backtests (没有成功的回测)")
                st.session_state.scan_results = None
                st.stop()
            
            # 保存结果到session state
            results_df = pd.DataFrame(results_list)
            results_df = results_df.sort_values('Sharpe', ascending=False)
            st.session_state.scan_results = results_df
        
        # 显示结果（如果存在）
        if st.session_state.scan_results is not None:
            results_df = st.session_state.scan_results
            prices = st.session_state.scan_prices
            
            st.subheader("🏆 Backtest Results (Sorted by Sharpe Ratio) (回测结果-按夏普比率排序)")
            
            # 格式化显示
            display_results = results_df.copy()
            display_results['Return'] = display_results['Return'].apply(lambda x: f"{x*100:+.2f}%")
            display_results['Win Rate'] = display_results['Win Rate'].apply(lambda x: f"{x*100:.1f}%")
            display_results['Sharpe'] = display_results['Sharpe'].apply(lambda x: f"{x:.2f}")
            display_results['Max DD'] = display_results['Max DD'].apply(lambda x: f"{x*100:.2f}%")
            display_results['Correlation'] = display_results['Correlation'].apply(lambda x: f"{x:.4f}")
            
            st.dataframe(
                display_results,
                use_container_width=True,
                height=400
            )
            
            # 添加交互式选择
            st.markdown("---")
            st.subheader("📊 Click to View Pair Details (点击查看配对详情)")
            
            # 创建配对选择器
            pair_options = [f"{row['Stock 1']}-{row['Stock 2']}" for _, row in results_df.iterrows()]
            
            selected_pair = st.selectbox(
                "Select a pair to view detailed charts (选择配对查看详细图表)",
                options=pair_options,
                index=0
            )
            
            # 解析选择的配对
            if selected_pair:
                stock1, stock2 = selected_pair.split('-')
                
                # 找到对应的结果
                pair_result = results_df[
                    (results_df['Stock 1'] == stock1) & 
                    (results_df['Stock 2'] == stock2)
                ].iloc[0]
                
                # 显示配对信息卡片
                st.markdown(f"### 📌 {stock1} - {stock2}")
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Return (回报)", f"{pair_result['Return']*100:+.2f}%")
                col2.metric("Sharpe (夏普)", f"{pair_result['Sharpe']:.2f}")
                col3.metric("Win Rate (胜率)", f"{pair_result['Win Rate']*100:.1f}%")
                col4.metric("Max DD (最大回撤)", f"{pair_result['Max DD']*100:.2f}%")
                
                # 重新运行该配对的回测以获取详细数据
                with st.spinner(f"Loading charts for {stock1}-{stock2}... (正在加载图表...)"):
                    strategy = TraditionalPairsTrading(
                        prices, stock1, stock2,
                        z_entry=z_entry,
                        z_exit=z_exit,
                        lookback=lookback,
                        transaction_cost=transaction_cost,
                        allow_short=allow_short
                    )
                    
                    detailed_result = strategy.backtest()
                
                # 绘制图表
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                
                # 1. 价格走势
                ax1 = axes[0, 0]
                pair_prices = prices[[stock1, stock2]].dropna()
                norm_prices = pair_prices / pair_prices.iloc[0] * 100
                ax1.plot(norm_prices.index, norm_prices[stock1], label=stock1, linewidth=2)
                ax1.plot(norm_prices.index, norm_prices[stock2], label=stock2, linewidth=2)
                ax1.set_title(f'{stock1} vs {stock2} - Normalized Prices', fontweight='bold', fontsize=12)
                ax1.set_ylabel('Price (Base=100)')
                ax1.legend()
                ax1.grid(alpha=0.3)
                
                # 2. Z-Score
                ax2 = axes[0, 1]
                z_scores = strategy.prices['z_score']
                ax2.plot(z_scores.index, z_scores, linewidth=1.5, alpha=0.8)
                ax2.axhline(y=z_entry, color='r', linestyle='--', label=f'±{z_entry}σ', linewidth=1.5)
                ax2.axhline(y=-z_entry, color='r', linestyle='--', linewidth=1.5)
                ax2.axhline(y=z_exit, color='g', linestyle='--', label=f'±{z_exit}σ', alpha=0.7, linewidth=1.5)
                ax2.axhline(y=-z_exit, color='g', linestyle='--', alpha=0.7, linewidth=1.5)
                ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
                ax2.fill_between(z_scores.index, z_entry, z_entry+1, alpha=0.1, color='red')
                ax2.fill_between(z_scores.index, -z_entry, -z_entry-1, alpha=0.1, color='red')
                ax2.set_title('Spread Z-Score', fontweight='bold', fontsize=12)
                ax2.set_ylabel('Z-Score')
                ax2.legend()
                ax2.grid(alpha=0.3)
                
                # 3. 权益曲线
                ax3 = axes[1, 0]
                equity = pd.Series(detailed_result['equity_curve'])
                ax3.plot(equity.values, linewidth=2.5, color='green')
                ax3.axhline(y=100000, color='k', linestyle=':', alpha=0.5, label='Initial Capital')
                ax3.set_title(f"Equity Curve (Return={pair_result['Return']*100:.2f}%)", fontweight='bold', fontsize=12)
                ax3.set_ylabel('Capital ($)')
                ax3.set_xlabel('Trading Days')
                ax3.legend()
                ax3.grid(alpha=0.3)
                
                # 4. 交易统计
                ax4 = axes[1, 1]
                if len(detailed_result['trades']) > 0:
                    trades_df = pd.DataFrame(detailed_result['trades'])
                    ax4.hist(trades_df['P&L %'], bins=20, edgecolor='black', alpha=0.7, color='steelblue')
                    ax4.axvline(x=0, color='r', linestyle='--', linewidth=2)
                    ax4.set_title('Trade P&L Distribution', fontweight='bold', fontsize=12)
                    ax4.set_xlabel('P&L (%)')
                    ax4.set_ylabel('Frequency')
                    ax4.grid(alpha=0.3)
                else:
                    ax4.text(0.5, 0.5, 'No Trades', ha='center', va='center', fontsize=16)
                    ax4.set_title('Trade P&L Distribution', fontweight='bold', fontsize=12)
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # 交易明细
                if len(detailed_result['trades']) > 0:
                    st.subheader("📋 Trade Details (交易明细)")
                    
                    trades_detail_df = pd.DataFrame(detailed_result['trades'])
                    trades_detail_df['Entry Date'] = pd.to_datetime(trades_detail_df['Entry Date']).dt.date
                    trades_detail_df['Exit Date'] = pd.to_datetime(trades_detail_df['Exit Date']).dt.date
                    trades_detail_df['P&L'] = trades_detail_df['P&L'].apply(lambda x: f"${x:,.2f}")
                    trades_detail_df['P&L %'] = trades_detail_df['P&L %'].apply(lambda x: f"{x:+.2f}%")
                    
                    st.dataframe(
                        trades_detail_df,
                        use_container_width=True,
                        height=300
                    )
            
            # 推荐配对
            st.subheader("⭐ Recommended Pairs (推荐配对)")
            
            good_pairs = results_df[
                (results_df['Sharpe'] > 1.0) & 
                (results_df['Max DD'] > -0.20)
            ]
            
            if len(good_pairs) > 0:
                st.success(f"Found {len(good_pairs)} high-quality pairs: (找到{len(good_pairs)}个优质配对：)")
                
                for idx, row in good_pairs.head(5).iterrows():
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Pair (配对)", f"{row['Stock 1']}-{row['Stock 2']}")
                    col2.metric("Return (回报)", f"{row['Return']*100:.2f}%")
                    col3.metric("Sharpe (夏普)", f"{row['Sharpe']:.2f}")
                    col4.metric("Win Rate (胜率)", f"{row['Win Rate']*100:.1f}%")
            else:
                st.warning("No pairs meet quality criteria (Sharpe>1.0, Max DD>-20%) (没有配对符合质量标准)")
    
    # ==================== 模式2: 测试单个配对 ====================
    
    else:  # Test Single Pair
        st.header("📈 Test Single Pair (测试单个配对)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            stock1 = st.text_input("Stock 1 (Ticker) (股票1代码)", value="BAC").upper()
        
        with col2:
            stock2 = st.text_input("Stock 2 (Ticker) (股票2代码)", value="MS").upper()
        
        if st.button("📊 Run Backtest (运行回测)", type="primary"):
            
            with st.spinner(f"Downloading data for {stock1} and {stock2}... (正在下载数据...)"):
                prices = download_stocks([stock1, stock2], start_date, end_date)
            
            if prices.empty or len(prices.columns) < 2:
                st.error("❌ Failed to download data for both stocks (下载数据失败)")
                return
            
            if stock1 not in prices.columns or stock2 not in prices.columns:
                st.error(f"❌ Missing data for {stock1 if stock1 not in prices.columns else stock2} (缺少数据)")
                return
            
            st.success(f"✅ Downloaded {len(prices)} days of data (已下载{len(prices)}天数据)")
            
            # 计算相关性
            correlation = prices[stock1].corr(prices[stock2])
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Data Points (数据点数)", len(prices))
            col2.metric("Correlation (相关系数)", f"{correlation:.4f}")
            
            if correlation < 0.7:
                col3.warning("⚠️ Low correlation (低相关性)")
            elif correlation < 0.85:
                col3.info("ℹ️ Medium correlation (中等相关性)")
            else:
                col3.success("✅ High correlation (高相关性)")
            
            # 回测
            with st.spinner("Running backtest... (正在运行回测...)"):
                strategy = TraditionalPairsTrading(
                    prices, stock1, stock2,
                    z_entry=z_entry,
                    z_exit=z_exit,
                    lookback=lookback,
                    transaction_cost=transaction_cost,
                        allow_short=allow_short
                )
                
                result = strategy.backtest()
            
            # 显示结果
            st.subheader("📊 Backtest Results (回测结果)")
            
            col1, col2, col3, col4 = st.columns(4)
            
            col1.metric(
                "Total Return (总回报)",
                f"{result['Total Return']*100:+.2f}%",
                delta=f"${result['Final Capital']-100000:,.0f}"
            )
            col2.metric("Sharpe Ratio (夏普比率)", f"{result['Sharpe Ratio']:.2f}")
            col3.metric("Win Rate (胜率)", f"{result['Win Rate']*100:.1f}%")
            col4.metric("Max Drawdown (最大回撤)", f"{result['Max Drawdown']*100:.2f}%")
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Number of Trades (交易次数)", result['Num Trades'])
            col2.metric("Avg P&L per Trade (平均每笔盈亏)", f"{result['Avg P&L %']:.2f}%")
            col3.metric("Avg Holding Days (平均持仓天数)", f"{result['Avg Days']:.1f}")
            col4.metric("Final Capital (最终资金)", f"${result['Final Capital']:,.0f}")
            
            # 可视化
            st.subheader("📈 Charts (图表)")
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # 1. 价格走势
            ax1 = axes[0, 0]
            norm_prices = prices[[stock1, stock2]] / prices[[stock1, stock2]].iloc[0] * 100
            ax1.plot(norm_prices.index, norm_prices[stock1], label=stock1, linewidth=2)
            ax1.plot(norm_prices.index, norm_prices[stock2], label=stock2, linewidth=2)
            ax1.set_title(f'{stock1} vs {stock2} - Normalized Prices', fontweight='bold', fontsize=12)
            ax1.set_ylabel('Price (Base=100)')
            ax1.legend()
            ax1.grid(alpha=0.3)
            
            # 2. Z-Score
            ax2 = axes[0, 1]
            z_scores = strategy.prices['z_score']
            ax2.plot(z_scores.index, z_scores, linewidth=1.5, alpha=0.8)
            ax2.axhline(y=z_entry, color='r', linestyle='--', label=f'±{z_entry}σ', linewidth=1.5)
            ax2.axhline(y=-z_entry, color='r', linestyle='--', linewidth=1.5)
            ax2.axhline(y=z_exit, color='g', linestyle='--', label=f'±{z_exit}σ', alpha=0.7, linewidth=1.5)
            ax2.axhline(y=-z_exit, color='g', linestyle='--', alpha=0.7, linewidth=1.5)
            ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
            ax2.fill_between(z_scores.index, z_entry, z_entry+1, alpha=0.1, color='red')
            ax2.fill_between(z_scores.index, -z_entry, -z_entry-1, alpha=0.1, color='red')
            ax2.set_title('Spread Z-Score', fontweight='bold', fontsize=12)
            ax2.set_ylabel('Z-Score')
            ax2.legend()
            ax2.grid(alpha=0.3)
            
            # 3. 权益曲线
            ax3 = axes[1, 0]
            equity = pd.Series(result['equity_curve'])
            ax3.plot(equity.values, linewidth=2.5, color='green')
            ax3.axhline(y=100000, color='k', linestyle=':', alpha=0.5, label='Initial Capital')
            ax3.set_title(f"Equity Curve (Return={result['Total Return']*100:.2f}%)", fontweight='bold', fontsize=12)
            ax3.set_ylabel('Capital ($)')
            ax3.set_xlabel('Trading Days')
            ax3.legend()
            ax3.grid(alpha=0.3)
            
            # 4. 交易统计
            ax4 = axes[1, 1]
            if len(result['trades']) > 0:
                trades_df = pd.DataFrame(result['trades'])
                ax4.hist(trades_df['P&L %'], bins=20, edgecolor='black', alpha=0.7)
                ax4.axvline(x=0, color='r', linestyle='--', linewidth=2)
                ax4.set_title('Trade P&L Distribution', fontweight='bold', fontsize=12)
                ax4.set_xlabel('P&L (%)')
                ax4.set_ylabel('Frequency')
                ax4.grid(alpha=0.3)
            else:
                ax4.text(0.5, 0.5, 'No Trades', ha='center', va='center', fontsize=16)
                ax4.set_title('Trade P&L Distribution', fontweight='bold', fontsize=12)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # 交易明细
            if len(result['trades']) > 0:
                st.subheader("📋 Trade Details (交易明细)")
                
                trades_df = pd.DataFrame(result['trades'])
                trades_df['Entry Date'] = pd.to_datetime(trades_df['Entry Date']).dt.date
                trades_df['Exit Date'] = pd.to_datetime(trades_df['Exit Date']).dt.date
                trades_df['P&L'] = trades_df['P&L'].apply(lambda x: f"${x:,.2f}")
                trades_df['P&L %'] = trades_df['P&L %'].apply(lambda x: f"{x:+.2f}%")
                
                st.dataframe(
                    trades_df,
                    use_container_width=True,
                    height=300
                )

if __name__ == "__main__":
    main()