
# Disable SSL verification for development/local environments with proxy/cert issues
import os
import ssl
import requests
import urllib3

# Suppress SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 1. Patch ssl module for urllib
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

import streamlit as st
import pandas as pd
import numpy as np
import scipy.optimize as sco
import plotly.graph_objects as go
import plotly.express as px
import FinanceDataReader as fdr
import yfinance as yf
from pykrx import stock
from datetime import datetime, timedelta

# Page Configuration
st.set_page_config(
    page_title="Portfolio Theory Web App",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Utilities & Data Cache ---

@st.cache_data
def get_kr_stock_list():
    """Returns a curated list of Korean stocks by industry."""
    data = {
        'Code': [
            '005930', '000660', # 반도체: 삼성전자, SK하이닉스
            '005380', '000270', # 자동차: 현대차, 기아
            '373220', '006400', # 2차전지: LG에너지솔루션, 삼성SDI
            '207940', '068270', # 바이오: 삼성바이오로직스, 셀트리온
            '105560', '055550', # 금융: KB금융, 신한지주
            '035420', '035720', # 인터넷/플랫폼: NAVER, 카카오
            '329180', '010140', # 조선: HD현대중공업, 삼성중공업
            '097950', '003230', # 식품/음료: CJ제일제당, 삼양식품
            '012450', '079550', # 방산: 한화에어로스페이스, LIG넥스원
            '096770', '010950', # 에너지/화학: SK이노베이션, S-Oil
            '000720', '028260', # 건설/인프라: 현대건설, 삼성물산
            '017670', '030200', # 통신: SK텔레콤, KT
        ],
        'Name': [
            '삼성전자', 'SK하이닉스',
            '현대차', '기아',
            'LG에너지솔루션', '삼성SDI',
            '삼성바이오로직스', '셀트리온',
            'KB금융', '신한지주',
            'NAVER', '카카오',
            'HD현대중공업', '삼성중공업',
            'CJ제일제당', '삼양식품',
            '한화에어로스페이스', 'LIG넥스원',
            'SK이노베이션', 'S-Oil',
            '현대건설', '삼성물산',
            'SK텔레콤', 'KT'
        ],
        'Industry': [
            '반도체', '반도체',
            '자동차', '자동차',
            '2차전지', '2차전지',
            '바이오', '바이오',
            '금융', '금융',
            '인터넷/플랫폼', '인터넷/플랫폼',
            '조선', '조선',
            '식품/음료', '식품/음료',
            '방산', '방산',
            '에너지/화학', '에너지/화학',
            '건설/인프라', '건설/인프라',
            '통신', '통신'
        ]
    }
    df = pd.DataFrame(data)
    df['Display'] = df['Industry'] + " | " + df['Name'] + " (" + df['Code'] + ")"
    return df[['Display', 'Code', 'Name']]

@st.cache_data
def get_us_stock_list():
    """Returns a curated list of US stocks by industry."""
    data = {
        'Symbol': [
            'NVDA', 'AAPL', # IT/반도체
            'MSFT', 'GOOGL', # 소프트웨어
            'JPM', 'BRK-B', # 금융
            'UNH', 'LLY', # 헬스케어
            'AMZN', 'WMT', # 소비재
            'XOM', 'CVX', # 에너지
            'RTX', 'LMT', # 항공/방산
            'PG', 'KO', # 필수소비재
            'ASML', 'AMAT', # 반도체 장비
            'NFLX', 'DIS', # 엔터/미디어
            'V', 'MA', # 결제/핀테크
            'NUE', 'FCX' # 철강/광물
        ],
        'Name': [
            'NVIDIA', 'Apple',
            'Microsoft', 'Alphabet',
            'JPMorgan', 'Berkshire Hathaway',
            'UnitedHealth', 'Eli Lilly',
            'Amazon', 'Walmart',
            'Exxon Mobil', 'Chevron',
            'RTX', 'Lockheed Martin',
            'Procter & Gamble', 'Coca-Cola',
            'ASML', 'Applied Materials',
            'Netflix', 'Disney',
            'Visa', 'Mastercard',
            'Nucor', 'Freeport-McMoRan'
        ],
        'Industry': [
            'IT/반도체', 'IT/반도체',
            '소프트웨어', '소프트웨어',
            '금융', '금융',
            '헬스케어', '헬스케어',
            '소비재', '소비재',
            '에너지', '에너지',
            '항공/방산', '항공/방산',
            '필수소비재', '필수소비재',
            '반도체 장비', '반도체 장비',
            '엔터/미디어', '엔터/미디어',
            '결제/핀테크', '결제/핀테크',
            '철강/광물', '철강/광물'
        ]
    }
    df = pd.DataFrame(data)
    df['Display'] = df['Industry'] + " | " + df['Symbol'] + " - " + df['Name']
    return df[['Display', 'Symbol', 'Name']]

@st.cache_data
def fetch_price_data(tickers, start_date, end_date):
    """
    Fetches adjusted close prices using Hybrid approach + SQLite Caching:
    1. Check DB for existing data.
    2. Fetch missing data from API (pykrx/yfinance) and update DB.
    3. Load full synchronized data from DB.
    """
    # Import locally to avoid issues or circular deps
    from database_manager import DatabaseManager
    db = DatabaseManager()
    
    # pykrx requires YYYYMMDD string format
    str_start = start_date.strftime("%Y%m%d")
    str_end = end_date.strftime("%Y%m%d")
    
    # 1. Update DB for each ticker
    for ticker_info in tickers:
        symbol = ticker_info['symbol']
        name = ticker_info.get('name', symbol)
        source = ticker_info.get('source', 'AUTO')
        
        # Check last available date in DB
        last_db_date = db.get_last_date(symbol)
        
        fetch_start = start_date
        if last_db_date:
            # If we have data up to X, we need X+1 onwards
            fetch_start = last_db_date + timedelta(days=1)
            
        # Optimization: Fetch only if fetch_start is within required range
        if fetch_start > end_date:
            continue
            
        # Fetch Missing Data
        fetched_series = None
        try:
            # KRX via pykrx
            if source == 'KRX' or source == 'KRX_INDEX' or (str(symbol).isdigit() and len(str(symbol)) == 6) or symbol in ['1001', '2001']:
                try:
                    curr_str_start = fetch_start.strftime("%Y%m%d")
                    # Index
                    if symbol in ['1001', '2001']: 
                         df = stock.get_index_ohlcv(curr_str_start, str_end, str(symbol))
                    # Stock
                    else:
                         df = stock.get_market_ohlcv(curr_str_start, str_end, symbol)
                    
                    if not df.empty:
                        fetched_series = df['종가']
                        fetched_series.index.name = 'Date'
                except Exception:
                    pass

            # US/Global via yfinance
            if fetched_series is None: 
                try:
                    # yfinance is robust enough to handle date ranges
                    df = yf.download(symbol, start=fetch_start, end=end_date + timedelta(days=1), progress=False)
                    if not df.empty:
                        if isinstance(df.columns, pd.MultiIndex):
                             fetched_series = df['Adj Close'][symbol] if 'Adj Close' in df else df['Close'][symbol]
                        else:
                            fetched_series = df['Adj Close'] if 'Adj Close' in df else df['Close']
                except Exception:
                    pass
                
                # Fallback to FDR
                if fetched_series is None:
                    try:
                        df = fdr.DataReader(symbol, fetch_start, end_date)
                        if not df.empty:
                            fetched_series = df['Adj Close'] if 'Adj Close' in df else df['Close']
                    except Exception:
                        pass
        except Exception:
             pass
            
        # Save to DB
        if fetched_series is not None and not fetched_series.empty:
            # Ensure index is datetime
            fetched_series.index = pd.to_datetime(fetched_series.index)
            db.save_price_data(symbol, fetched_series)

    # 2. Load Combined Data from DB (Full Range)
    symbols_to_load = [t['symbol'] for t in tickers]
    df_db = db.load_price_data(symbols_to_load, start_date, end_date)
    
    if df_db.empty:
        # If DB is empty and fetch failed, return empty to trigger fallback logic or warning
        return pd.DataFrame()
        
    # 3. Rename Columns (Symbol -> Name)
    # The DB stores by Symbol, we map back to Names for the app
    symbol_to_name = {t['symbol']: t.get('name', t['symbol']) for t in tickers}
    df_db.rename(columns=symbol_to_name, inplace=True)
    
    # 4. Align Data (ffill + dropna)
    # Forward fill to propagate last valid price for holidays (especially across KR/US markets)
    df_aligned = df_db.ffill()
    
    # Drop rows at the beginning where data is missing (e.g. earlier start date than asset IPO or first alignment)
    df_aligned = df_aligned.dropna()
    
    return df_aligned

# --- Sidebar ---
st.sidebar.title("Asset Selection")

# 1. Date Range
start_date = st.sidebar.date_input("Start Date", datetime.now() - timedelta(days=365*3))
end_date = st.sidebar.date_input("End Date", datetime.now())

# 2. KR Stocks
st.sidebar.subheader("Korean Stocks (KOSPI & KOSDAQ)")
kr_stocks_df = get_kr_stock_list()
selected_kr_options = st.sidebar.multiselect(
    "Search & Select KR Stocks",
    options=kr_stocks_df['Display'].tolist(),
    default=[]
)
selected_kr_tickers = []
for option in selected_kr_options:
    row = kr_stocks_df[kr_stocks_df['Display'] == option].iloc[0]
    selected_kr_tickers.append({'symbol': row['Code'], 'source': 'KRX', 'name': row['Name']})

# 3. US Stocks
st.sidebar.subheader("US Stocks (S&P 500 & Others)")
us_stocks_df = get_us_stock_list()
selected_us_options = st.sidebar.multiselect(
    "Search & Select US Stocks",
    options=us_stocks_df['Display'].tolist() if not us_stocks_df.empty else [],
    default=[]
)
selected_us_tickers = []
for option in selected_us_options:
    if not us_stocks_df.empty:
        row = us_stocks_df[us_stocks_df['Display'] == option].iloc[0]
        selected_us_tickers.append({'symbol': row['Symbol'], 'source': 'YF', 'name': row['Name']})

# Custom US Input
custom_us = st.sidebar.text_input("Add Custom US Tickers (comma separated, e.g. TSLA, NVDA)")
if custom_us:
    for t in custom_us.split(','):
        t = t.strip().upper()
        if t:
            selected_us_tickers.append({'symbol': t, 'source': 'YF', 'name': t})


# 4. Indices & Special Assets
st.sidebar.subheader("Market Indices & Assets")

indices_config = [
    # Label, Symbol, Source
    # ("KOSPI Index", "1001", "KRX_INDEX"), # Temporarily Disabled
    # ("KOSDAQ Index", "2001", "KRX_INDEX"), # Temporarily Disabled
    ("S&P 500 Index (ETF)", "SPY", "YF"), 
    ("Gold (ETF)", "GLD", "YF"),
    ("Real Estate (US REITs)", "VNQ", "YF"),
    ("US Bond 10Y (ETF)", "IEF", "YF"),
    ("US Bond 20Y (ETF)", "TLT", "YF"),
]

selected_indices = []
for label, symbol, source in indices_config:
    if st.sidebar.checkbox(label, value=True if "S&P 500" in label else False):
        selected_indices.append({'symbol': symbol, 'source': source, 'name': label})

# 5. Risk Info
st.sidebar.subheader("Parameters")
risk_free_rate = st.sidebar.number_input("Risk-Free Rate (%)", value=3.5, step=0.1) / 100

# 6. Backtest Configuration
st.sidebar.subheader("Backtest Configuration")
lookback_period = st.sidebar.number_input("Lookback Period (Days)", min_value=60, value=252, help="Days of past data to use for optimization (e.g., 252 for 1 year)")
rebalance_freq = st.sidebar.selectbox("Rebalance Frequency", options=["Monthly (20 days)", "Quarterly (60 days)", "Yearly (252 days)"], index=1)

rebalance_days_map = {
    "Monthly (20 days)": 20,
    "Quarterly (60 days)": 60,
    "Yearly (252 days)": 252
}
rebalance_days = rebalance_days_map[rebalance_freq]


# --- Main Logic ---

st.title("Portfolio Theory Simulation")

# Combine all selected assets
all_assets = selected_kr_tickers + selected_us_tickers + selected_indices

df_prices = pd.DataFrame() # Initialize to avoid NameError

if not all_assets:
    st.info("Please select assets to fetch to begin.")
else:
    with st.spinner("Fetching data..."):
        df_fetched = fetch_price_data(all_assets, start_date, end_date)
        if not df_fetched.empty:
            df_prices = df_fetched

if df_prices.empty:
    st.info("Please select assets to fetch to begin.")
else:
    # Drop columns with too many NaNs to avoid calculation errors
    df_prices = df_prices.dropna(axis=1, how='all').dropna()
    
    if df_prices.shape[1] < 2:
        st.warning("Needs at least 2 valid asset columns for portfolio optimization.")
    else:
        # --- Backtest Engine ---
        def backtest_portfolio(returns_df, lookback, rebalance_period, rf_rate):
            """
            Simulates periodic rebalancing using ONLY past data (No Look-Ahead Bias).
            Returns:
                backtest_res_df: DataFrame of daily portfolio returns
                weights_df: DataFrame of weights at each rebalance date
                error_message: str or None
            """
            n_assets = len(returns_df.columns)
            n_days = len(returns_df)
            
            # We need at least lookback + 1 days
            if n_days < lookback + 1:
                return None, None, "Not enough data for the specified lookback period."

            # Portfolio values
            portfolio_daily_returns = []
            dates = []
            
            # To record weights
            weights_record = []
            rebalance_dates = []
            
            current_day = lookback
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            while current_day < n_days:
                # 1. Training Window (Past Data)
                train_returns = returns_df.iloc[current_day - lookback : current_day]
                
                # 2. Optimize Weights
                mu = train_returns.mean() * 252
                cov = train_returns.cov() * 252
                
                # Max Sharpe Optimization
                def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
                    p_ret = np.sum(mean_returns * weights)
                    p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                    return -(p_ret - risk_free_rate) / p_vol

                constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
                bounds = tuple((0, 1) for _ in range(n_assets))
                init_guess = n_assets * [1. / n_assets,]
                
                try:
                    result = sco.minimize(neg_sharpe_ratio, init_guess, args=(mu, cov, rf_rate),
                                        method='SLSQP', bounds=bounds, constraints=constraints)
                    weights = result.x
                except:
                    # Fallback to equal weights if optimization fails
                    weights = np.array([1/n_assets] * n_assets)
                
                # Record weights
                weights_record.append(weights)
                rebalance_dates.append(returns_df.index[current_day])
                
                # 3. Apply weights to "Test" Window (Next Period)
                next_rebalance = min(current_day + rebalance_period, n_days)
                test_returns_slice = returns_df.iloc[current_day : next_rebalance]
                
                period_port_ret = test_returns_slice.dot(weights)
                
                portfolio_daily_returns.extend(period_port_ret.tolist())
                dates.extend(test_returns_slice.index.tolist())
                
                current_day = next_rebalance
                
                # Progress
                prog = min(current_day / n_days, 1.0)
                progress_bar.progress(prog)
            
            status_text.empty()
            progress_bar.empty()
            
            backtest_res_df = pd.DataFrame({'Portfolio': portfolio_daily_returns}, index=dates)
            weights_df = pd.DataFrame(weights_record, index=rebalance_dates, columns=returns_df.columns)
            
            return backtest_res_df, weights_df, None

        # --- Tabs ---
        tab1, tab2, tab3, tab4 = st.tabs(["Asset Analysis", "Efficient Frontier", "Portfolio Optimization", "Backtest Results"])

        with tab1:
            st.subheader(f"Price History (Normalized) - {len(all_assets)} Assets")
            norm_data = df_prices / df_prices.iloc[0] * 100
            st.line_chart(norm_data)
            
            st.subheader("Correlation Matrix")
            daily_returns = df_prices.pct_change().dropna()
            corr = daily_returns.corr()
            fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r')
            st.plotly_chart(fig_corr)

        with tab2:
            st.subheader("Efficient Frontier (Static - Full Date Range)")
            
            daily_returns = df_prices.pct_change().dropna()
            mean_returns = daily_returns.mean() * 252
            cov_matrix = daily_returns.cov() * 252
            
            n_assets_sim = len(daily_returns.columns)
            
            # Simulation
            num_portfolios = 5000
            results = np.zeros((3, num_portfolios))
            weights_record = []
            
            for i in range(num_portfolios):
                weights = np.random.random(n_assets_sim)
                weights /= np.sum(weights)
                weights_record.append(weights)
                
                p_return = np.sum(mean_returns * weights)
                p_std_dev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                
                results[0,i] = p_std_dev
                results[1,i] = p_return
                results[2,i] = (p_return - risk_free_rate) / p_std_dev
            
            results_frame = pd.DataFrame(results.T, columns=['Volatility', 'Return', 'Sharpe'])
            
            # Max Sharpe & Min Vol
            max_sharpe_idx = results_frame['Sharpe'].idxmax()
            min_vol_idx = results_frame['Volatility'].idxmin()
            
            max_sharpe_port = results_frame.iloc[max_sharpe_idx]
            min_vol_port = results_frame.iloc[min_vol_idx]
            
            # Plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=results_frame['Volatility'], y=results_frame['Return'],
                mode='markers',
                marker=dict(size=5, color=results_frame['Sharpe'], colorscale='Viridis', showscale=True),
                name='Portfolios'
            ))
            fig.add_trace(go.Scatter(
                x=[max_sharpe_port['Volatility']], y=[max_sharpe_port['Return']],
                mode='markers', marker=dict(color='red', size=15, symbol='star'),
                name='Max Sharpe'
            ))
            fig.add_trace(go.Scatter(
                x=[min_vol_port['Volatility']], y=[min_vol_port['Return']],
                mode='markers', marker=dict(color='blue', size=15, symbol='star'),
                name='Min Volatility'
            ))
            fig.update_layout(title="Efficient Frontier", xaxis_title="Annualized Volatility", yaxis_title="Annualized Return")
            st.plotly_chart(fig)

        with tab3:
            st.subheader("Static Optimization (Using Entire Period)")
            st.info("This tab calculates ONE optimal portfolio using the entire selected date range. For dynamic changes over time, see the 'Backtest Results' tab.")
            
            daily_returns = df_prices.pct_change().dropna()
            mean_returns = daily_returns.mean() * 252
            cov_matrix = daily_returns.cov() * 252
            
            n_assets_opt = len(daily_returns.columns)

            def neg_sharpe(weights):
                p_ret = np.sum(mean_returns * weights)
                p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                return -(p_ret - risk_free_rate) / p_vol
            
            constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
            bounds = tuple((0, 1) for _ in range(n_assets_opt))
            init_guess = n_assets_opt * [1. / n_assets_opt,]
            
            try:
                opt_results = sco.minimize(neg_sharpe, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
                opt_weights = opt_results.x
            except:
                opt_weights = np.array([1/n_assets_opt] * n_assets_opt)
            
            df_weights = pd.DataFrame({
                'Asset': df_prices.columns,
                'Weight': opt_weights
            }).sort_values(by='Weight', ascending=False)
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.dataframe(df_weights.style.format({'Weight': '{:.2%}'}), hide_index=True)
            with col2:
                fig_pie = px.pie(df_weights, values='Weight', names='Asset', title="Portfolio Allocation")
                st.plotly_chart(fig_pie, use_container_width=True)

        with tab4:
            st.subheader("Backtest Performance (Walk-Forward Optimization)")
            st.write(f"**Strategy**: Rebalance every {rebalance_days} days | Lookback: {lookback_period} days | Objective: Max Sharpe Ratio")
            
            daily_returns = df_prices.pct_change().dropna()
            
            if len(daily_returns) < lookback_period + 1:
                st.warning(f"Not enough data ({len(daily_returns)} days) for lookback period ({lookback_period} days). Please extend the date range.")
            else:
                with st.spinner("Running backtest..."):
                    bt_res, bt_weights, err = backtest_portfolio(daily_returns, int(lookback_period), int(rebalance_days), risk_free_rate)
                
                if err:
                    st.error(err)
                elif bt_res is not None:
                    # Cumulative Returns
                    # 1. Strategy
                    bt_cum_ret = (1 + bt_res).cumprod()
                    bt_cum_ret.columns = ['Backtest Strategy']
                    
                    # 2. Equal Weight Benchmark
                    n_assets_bench = len(daily_returns.columns)
                    eq_weights = np.array([1/n_assets_bench] * n_assets_bench)
                    benchmark_ret = daily_returns.dot(eq_weights)
                    benchmark_ret = benchmark_ret.loc[bt_res.index]
                    eq_bench_cum_ret = (1 + benchmark_ret).cumprod()
                    eq_bench_cum_ret.name = 'Equal Weight Benchmark'
                    
                    # 3. S&P 500 Benchmark (SPY)
                    spy_cum_ret = None
                    try:
                        # Check if SPY is already in data
                        spy_col = [col for col in df_prices.columns if "SPY" in col or "S&P 500" in col]
                        if spy_col:
                            spy_ret = daily_returns[spy_col[0]].loc[bt_res.index]
                            spy_cum_ret = (1 + spy_ret).cumprod()
                            spy_cum_ret.name = 'S&P 500 (SPY)'
                        else:
                            # Fetch SPY if missing
                            spy_df = pd.DataFrame()
                            try:
                                spy_df = yf.download("SPY", start=start_date, end=end_date, progress=False)
                            except:
                                pass
                            
                            # Fallback to FDR
                            if spy_df.empty:
                                try:
                                    spy_df = fdr.DataReader("SPY", start=start_date, end=end_date)
                                except:
                                    pass

                            if not spy_df.empty:
                                if isinstance(spy_df.columns, pd.MultiIndex):
                                    spy_series = spy_df['Adj Close']['SPY'] if 'Adj Close' in spy_df else spy_df['Close']['SPY']
                                else:
                                    spy_series = spy_df['Adj Close'] if 'Adj Close' in spy_df else spy_df['Close']
                                
                                spy_ret = spy_series.pct_change().dropna()
                                # Align dates
                                spy_ret = spy_ret.reindex(bt_res.index).fillna(0)
                                spy_cum_ret = (1 + spy_ret).cumprod()
                                spy_cum_ret.name = 'S&P 500 (SPY)'
                    except Exception as e:
                        st.warning(f"Could not fetch SPY benchmark: {e}")

                    # Combine
                    dfs_to_concat = [bt_cum_ret, eq_bench_cum_ret]
                    if spy_cum_ret is not None:
                        dfs_to_concat.append(spy_cum_ret)
                        
                    combined_df = pd.concat(dfs_to_concat, axis=1)
                    
                    # Metrics Calculation Helper
                    def get_mdd(cum_ret_series):
                        roll_max = cum_ret_series.cummax()
                        drawdown = (cum_ret_series - roll_max) / roll_max
                        return drawdown.min(), drawdown

                    # 1. Strategy MDD
                    mdd_strat, dd_strat = get_mdd(bt_cum_ret['Backtest Strategy'])
                    
                    # 2. Equal Weight MDD
                    mdd_eq, dd_eq = get_mdd(eq_bench_cum_ret)
                    
                    # 3. SPY MDD
                    mdd_spy, dd_spy = None, None
                    if spy_cum_ret is not None:
                        mdd_spy, dd_spy = get_mdd(spy_cum_ret)

                    # Visualize Cumulative Returns
                    st.subheader("Cumulative Returns")
                    st.line_chart(combined_df)
                    
                    # Visualize Drawdown
                    st.subheader("Drawdown Analysis")
                    dd_df = pd.DataFrame({'Backtest Strategy': dd_strat, 'Equal Weight Benchmark': dd_eq})
                    if dd_spy is not None:
                        dd_df['S&P 500 (SPY)'] = dd_spy
                    st.line_chart(dd_df)

                    # Metrics Display
                    total_ret = combined_df.iloc[-1] - 1
                    days = len(combined_df)
                    
                    if days > 0:
                        cagr = (combined_df.iloc[-1]) ** (252/days) - 1
                        
                        st.write("### Performance Metrics")
                        # Row 1: Return & CAGR
                        k_cols = st.columns(len(dfs_to_concat))
                        
                        k_cols[0].metric("Strategy Return", f"{total_ret['Backtest Strategy']:.2%}", f"CAGR: {cagr['Backtest Strategy']:.2%}")
                        k_cols[1].metric("Equal Wt Return", f"{total_ret['Equal Weight Benchmark']:.2%}", f"CAGR: {cagr['Equal Weight Benchmark']:.2%}")
                        if spy_cum_ret is not None:
                            k_cols[2].metric("S&P 500 Return", f"{total_ret['S&P 500 (SPY)']:.2%}", f"CAGR: {cagr['S&P 500 (SPY)']:.2%}")
                        
                        # Row 2: MDD
                        st.write("### Risk Metrics (Max Drawdown)")
                        r_cols = st.columns(len(dfs_to_concat))
                        
                        r_cols[0].metric("Strategy MDD", f"{mdd_strat:.2%}", help="Maximum observed loss from a peak to a trough")
                        r_cols[1].metric("Equal Wt MDD", f"{mdd_eq:.2%}")
                        if mdd_spy is not None:
                            r_cols[2].metric("S&P 500 MDD", f"{mdd_spy:.2%}")

                        # --- Weights Visualization ---
                        st.markdown("---")
                        st.subheader("Portfolio Weight History (Dynamic Rebalancing)")
                        st.info("The strategy recalculates optimal weights every rebalancing period based on the lookback window. The chart below shows how the portfolio composition evolves.")
                        
                        if bt_weights is not None and not bt_weights.empty:
                            # Reset index to make Date a column for Plotly
                            bt_weights_reset = bt_weights.reset_index().rename(columns={'index': 'Date'})
                            # Melt for px.area
                            bt_weights_melted = bt_weights_reset.melt(id_vars=['Date'], var_name='Asset', value_name='Weight')
                            
                            fig_weights = px.area(bt_weights_melted, x='Date', y='Weight', color='Asset', 
                                                    title="Historical Portfolio Weights Allocation", markers=True)
                            fig_weights.update_layout(yaxis=dict(range=[0, 1.1])) # Add some headroom
                            st.plotly_chart(fig_weights, use_container_width=True)
                            
                            st.write("#### Detailed Rebalancing Weights Table")
                            st.caption("Each row represents a rebalancing event. Weights sum to 1.0 (100%).")
                            st.dataframe(bt_weights.style.format("{:.2%}"), use_container_width=True)
                        else:
                            st.info("No rebalancing events recorded. Try increasing the date range or decreasing the rebalancing frequency.")

                    else:
                        st.warning("Backtest produced no data points.")
