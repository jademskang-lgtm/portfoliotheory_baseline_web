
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
from pypfopt import risk_models
from datetime import datetime, timedelta

# Page Configuration
st.set_page_config(
    page_title="Portfolio Theory Web App",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Utilities & Data Cache ---

from asset_config import get_kr_stock_list, get_us_stock_list, indices_config as shared_indices_config
from database_manager import DatabaseManager

# --- Utilities & Data Cache ---

def get_kr_stocks_cached():
    return get_kr_stock_list()

def get_us_stocks_cached():
    return get_us_stock_list()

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
        
        # Check available date range in DB
        last_db_date = db.get_last_date(symbol)
        first_db_date = db.get_first_date(symbol)
        
        should_fetch = False
        final_fetch_start = start_date
        # final_fetch_end is implicitly the 'end_date' parameter of this function
        
        if not last_db_date or not first_db_date:
            # No data at all, fetch everything
            should_fetch = True
        else:
            db_min_ts = pd.to_datetime(first_db_date)
            db_max_ts = pd.to_datetime(last_db_date)
            
            # Check for missing PAST data
            if start_date < db_min_ts:
                should_fetch = True
                final_fetch_start = start_date # Need history
                # The fetch will go up to the function's 'end_date', overwriting existing data if needed.
            # Check for missing FUTURE data (only if not already fetching full range for past data)
            elif end_date > db_max_ts:
                should_fetch = True
                # Start from existing end to optimize
                final_fetch_start = db_max_ts + timedelta(days=1)
                # The fetch will go up to the function's 'end_date'.
                
        if not should_fetch:
            continue # No need to fetch for this ticker
            
        # Set fetch_start for the API calls
        fetch_start = final_fetch_start
        
        # Optimization: If fetch_start is already beyond end_date, no need to fetch
        if fetch_start > end_date:
            continue
            
        # Convert dates to string format for pykrx
        curr_str_start = fetch_start.strftime("%Y%m%d")
        curr_str_end = end_date.strftime("%Y%m%d") # Use the function's end_date
        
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
    
    # Check for assets with insufficient history
    # We compare against start_date (Timestamp)
    req_start_ts = pd.to_datetime(start_date)
    
    # Find first valid index for each asset
    # Note: apply on DataFrame can be slow, but here N=53 is small
    late_assets = []
    
    # Check each column
    for col in df_aligned.columns:
        valid_idx = df_aligned[col].first_valid_index()
        if valid_idx and valid_idx > req_start_ts + timedelta(days=7): # 7 days buffer for holidays
             late_assets.append(f"{col} (starts {valid_idx.date()})")
    
    if late_assets:
        st.warning(f"⚠️ The following assets have insufficient history for the requested period, limiting the common start date:\n" + "\n".join([f"- {a}" for a in late_assets[:10]]) + ("\n...and more" if len(late_assets) > 10 else ""))

    # Drop rows at the beginning where data is missing (e.g. earlier start date than asset IPO or first alignment)
    df_aligned = df_aligned.dropna()
    
    return df_aligned

# --- Sidebar ---
st.sidebar.title("Asset Selection")

# 1. Date Range & Reference
# lookback_period moved here as it defines the window for Tabs 1-3
lookback_period = st.sidebar.number_input("Lookback Period (Days)", min_value=60, value=252, help="Days of past data to use for analysis (Tabs 1-3) relative to Reference Date.")
ref_date = st.sidebar.date_input("Reference Date", datetime.now())

# Calculate start_date internally to ensure enough history for backtest + lookback
# We fetch 3 years or (lookback * 2) to be safe
fetch_days = max(365 * 3, lookback_period * 2) 
start_date = ref_date - timedelta(days=fetch_days)
end_date = ref_date # End date is the reference date

# Select All Option
select_all = st.sidebar.checkbox("Select ALL Assets", value=False, help="Selects all available assets.")

# 2. KR Stocks
st.sidebar.subheader("Korean Stocks (KOSPI & KOSDAQ)")
kr_stocks_df = get_kr_stocks_cached()
selected_kr_options = st.sidebar.multiselect(
    "Search & Select KR Stocks",
    options=kr_stocks_df['Display'].tolist(),
    default=kr_stocks_df['Display'].tolist() if select_all else [],
    disabled=select_all
)
selected_kr_tickers = []
for option in selected_kr_options:
    row = kr_stocks_df[kr_stocks_df['Display'] == option].iloc[0]
    selected_kr_tickers.append({'symbol': row['Code'], 'source': 'KRX', 'name': row['Name']})

# 3. US Stocks
st.sidebar.subheader("US Stocks (S&P 500 & Others)")
us_stocks_df = get_us_stocks_cached()
selected_us_options = st.sidebar.multiselect(
    "Search & Select US Stocks",
    options=us_stocks_df['Display'].tolist() if not us_stocks_df.empty else [],
    default=us_stocks_df['Display'].tolist() if select_all else [],
    disabled=select_all
)
selected_us_tickers = []
for option in selected_us_options:
    if not us_stocks_df.empty:
        row = us_stocks_df[us_stocks_df['Display'] == option].iloc[0]
        selected_us_tickers.append({'symbol': row['Symbol'], 'source': 'YF', 'name': row['Name']})

# Custom US Input
custom_us = st.sidebar.text_input("Add Custom US Tickers (comma separated, e.g. TSLA, NVDA)", disabled=select_all)
if custom_us:
    for t in custom_us.split(','):
        t = t.strip().upper()
        if t:
            selected_us_tickers.append({'symbol': t, 'source': 'YF', 'name': t})


# 4. Indices & Special Assets
st.sidebar.subheader("Market Indices & Assets")

# Config from shared file
indices_config = shared_indices_config

selected_indices = []
for label, symbol, source in indices_config:
    if st.sidebar.checkbox(label, value=True if (select_all or "S&P 500" in label) else False, disabled=select_all):
        selected_indices.append({'symbol': symbol, 'source': source, 'name': label})

# 5. Risk Info & Strategy
st.sidebar.subheader("Parameters")
risk_free_rate = st.sidebar.number_input("Risk-Free Rate (%)", value=3.5, step=0.1) / 100
selected_strategy = st.sidebar.selectbox(
    "Optimization Strategy", 
    ["Max Sharpe", "Risk Parity", "Maximum Diversification", "Minimum CVaR"],
    help="Select the objective function for portfolio optimization."
)
risk_model = st.sidebar.selectbox(
    "Risk Model",
    ["Sample Covariance", "Ledoit-Wolf Shrinkage"],
    help="Select the covariance estimation method. Ledoit-Wolf reduces noise in the covariance matrix."
)

# 6. Backtest Configuration
st.sidebar.subheader("Backtest Configuration")
# Lookback period is now global at top
rebalance_freq = st.sidebar.selectbox("Rebalance Frequency", options=["Monthly (20 days)", "Quarterly (60 days)", "Yearly (252 days)"], index=1)

rebalance_days_map = {
    "Monthly (20 days)": 20,
    "Quarterly (60 days)": 60,
    "Yearly (252 days)": 252
}
rebalance_days = rebalance_days_map[rebalance_freq]

# Backtest Period
bt_start_date = st.sidebar.date_input("Backtest Start Date", datetime.now() - timedelta(days=365))
bt_end_date = st.sidebar.date_input("Backtest End Date", datetime.now())

if bt_start_date >= bt_end_date:
    st.sidebar.error("Backtest Start Date must be before End Date.")


# --- Main Logic ---

st.title("Portfolio Theory Simulation")

# Combine all selected assets
all_assets = selected_kr_tickers + selected_us_tickers + selected_indices

df_prices = pd.DataFrame() # Initialize to avoid NameError

if not all_assets:
    st.info("Please select assets to fetch to begin.")
else:
    # Calculate required fetch range covering both Analysis and Backtest
    # Analysis Window: [ref_date - lookback, ref_date]
    # Backtest Window: [bt_start_date - lookback, bt_end_date] (Need lookback for first rebalance)
    
    analysis_start = pd.to_datetime(ref_date) - timedelta(days=int(lookback_period) * 2) # *2 buffer
    bt_start_needed = pd.to_datetime(bt_start_date) - timedelta(days=int(lookback_period) * 2)
    
    fetch_start = min(analysis_start, bt_start_needed)
    fetch_end = max(pd.to_datetime(ref_date), pd.to_datetime(bt_end_date))

    with st.spinner("Fetching data..."):
        df_fetched = fetch_price_data(all_assets, fetch_start, fetch_end)
        if not df_fetched.empty:
            df_prices = df_fetched

if df_prices.empty:
    st.info("Please select assets to fetch to begin.")
else:
    # Drop columns with too many NaNs to avoid calculation errors
    df_prices = df_prices.dropna(axis=1, how='all').dropna()
    
    # --- Data Slicing for Tabs 1-3 ---
    # Slice the last 'lookback_period' days for static analysis
    # Ensure we don't slice if data is shorter than lookback
    if len(df_prices) > lookback_period:
        df_analysis = df_prices.iloc[-int(lookback_period):]
    else:
        df_analysis = df_prices
    
    st.caption(f"Analysis Window (Tabs 1-3): Last {len(df_analysis)} days ending {ref_date.strftime('%Y-%m-%d')}")

    if df_prices.shape[1] < 2:
        st.warning("Needs at least 2 valid asset columns for portfolio optimization.")
    else:
        # --- Optimization Helper Function ---
        def calculate_covariance(returns, method="Sample Covariance"):
            """
            Calculates covariance matrix based on selected method.
            """
            if method == "Ledoit-Wolf Shrinkage":
                # CovarianceShrinkage requires a DataFrame
                if not isinstance(returns, pd.DataFrame):
                    returns = pd.DataFrame(returns)
                cs = risk_models.CovarianceShrinkage(returns, frequency=252)
                return cs.ledoit_wolf()
            else:
                return returns.cov() * 252

        def optimize_portfolio(returns_df, strategy, rf_rate, risk_model="Sample Covariance"):
            """
            Optimizes portfolio weights based on the selected strategy.
            strategies: 'Max Sharpe', 'Risk Parity', 'Maximum Diversification', 'Minimum CVaR'
            """
            n_assets = len(returns_df.columns)
            mu = returns_df.mean() * 252
            
            # Use helper to calculate covariance
            try:
                cov = calculate_covariance(returns_df, risk_model)
            except Exception as e:
                # Fallback to sample covariance if shrinkage fails (e.g. not enough data)
                # st.warning(f"Risk model failed: {e}. Falling back to sample covariance.")
                cov = returns_df.cov() * 252
            
            # Constraints & Bounds
            constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
            bounds = tuple((0, 1) for _ in range(n_assets))
            init_guess = np.array([1/n_assets] * n_assets)
            
            try:
                if strategy == "Max Sharpe":
                    def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
                        p_ret = np.sum(mean_returns * weights)
                        p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                        return -(p_ret - risk_free_rate) / p_vol
                    
                    result = sco.minimize(neg_sharpe_ratio, init_guess, args=(mu, cov, rf_rate),
                                        method='SLSQP', bounds=bounds, constraints=constraints)
                                        
                elif strategy == "Risk Parity":
                    # Risk Contribution = w_i * (Sigma * w)_i
                    # Target Risk Contribution = Total Risk / N
                    def risk_parity_obj(weights, cov_matrix):
                        port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                        risk_contributions = weights * np.dot(cov_matrix, weights) / port_vol
                        target_risk = port_vol / len(weights)
                        return np.sum((risk_contributions - target_risk)**2)
                        
                    result = sco.minimize(risk_parity_obj, init_guess, args=(cov,),
                                        method='SLSQP', bounds=bounds, constraints=constraints)

                elif strategy == "Maximum Diversification":
                    # Maximize Diversification Ratio = (w * vol_vec) / port_vol
                    # Minimize -Ratio
                    vol_vec = np.sqrt(np.diag(cov))
                    def neg_diversification_ratio(weights, cov_matrix, vol_vector):
                        w_avg_vol = np.dot(weights, vol_vector)
                        port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                        return - (w_avg_vol / port_vol)
                        
                    result = sco.minimize(neg_diversification_ratio, init_guess, args=(cov, vol_vec),
                                        method='SLSQP', bounds=bounds, constraints=constraints)

                elif strategy == "Minimum CVaR":
                    # Min CVaR 95% (expected loss of worst 5%)
                    # Use historical simulation approach (approximation for SLSQP)
                    # We minimize the average of the worst 5% returns of the portfolio
                    def cvar_obj(weights, returns_data):
                        # Calculate daily portfolio returns
                        port_rets = returns_data.dot(weights)
                        # Sort and take worst 5%
                        cutoff_index = int(len(port_rets) * 0.05)
                        if cutoff_index == 0: cutoff_index = 1
                        worst_rets = port_rets.nsmallest(cutoff_index)
                        # CVaR is negative of mean (since returns are negative in loss)
                        # But we want to Minimize Loss (Maximize Return), so Minimize CVaR value.
                        # Wait, CVaR is usually defined as a positive loss.
                        # Here returns can be negative. We want to maximize the mean of the tail (make it less negative).
                        # So Minimize - (Mean of Worst 5%)
                        return -worst_rets.mean()
                        
                    result = sco.minimize(cvar_obj, init_guess, args=(returns_df,),
                                        method='SLSQP', bounds=bounds, constraints=constraints)
                else:
                    return np.array([1/n_assets] * n_assets)

                weights = result.x
            except:
                weights = np.array([1/n_assets] * n_assets)
            
            # Filter small weights (< 0.01%)
            weights[weights < 0.0001] = 0.0
            if np.sum(weights) > 0:
                weights /= np.sum(weights)
            else:
                weights = np.array([1/n_assets] * n_assets)
            
            return weights

        # --- Backtest Engine ---
        def backtest_portfolio(returns_df, lookback, rebalance_period, rf_rate, strategy="Max Sharpe", risk_model="Sample Covariance"):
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
                weights = optimize_portfolio(train_returns, strategy, rf_rate, risk_model)
                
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
        # --- Tabs ---
        tab1, tab2, tab3, tab4 = st.tabs(["Asset Analysis", "Efficient Frontier", "Portfolio Optimization", "Backtest Results"])

        with tab1:
            st.subheader(f"Price History (Normalized) - {len(all_assets)} Assets")
            # For Price History chart, we still show the sliced window content to match analysis
            norm_data = df_analysis / df_analysis.iloc[0] * 100
            st.line_chart(norm_data)
            
            st.subheader("Correlation Matrix")
            # Use on-the-fly calculation based on df_analysis
            daily_returns_analysis = df_analysis.pct_change().dropna()
            corr = daily_returns_analysis.corr()
                
            fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r')
            st.plotly_chart(fig_corr)

        with tab2:
            st.subheader("Efficient Frontier (Static Analysis Window)")
            
            daily_returns_analysis = df_analysis.pct_change().dropna()
            mean_returns = daily_returns_analysis.mean() * 252
            cov_matrix = daily_returns_analysis.cov() * 252
            n_assets_sim = len(daily_returns_analysis.columns)
            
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
            st.subheader("Static Optimization (Analysis Window)")
            st.info(f"Optimizing based on the Lookback Period ({lookback_period} days) ending on {ref_date.strftime('%Y-%m-%d')}.")
            
            daily_returns_analysis = df_analysis.pct_change().dropna()
            mean_returns = daily_returns_analysis.mean() * 252
            cov_matrix = daily_returns_analysis.cov() * 252
            n_assets_opt = len(daily_returns_analysis.columns)
            
            try:
                # Use helper function
                opt_weights = optimize_portfolio(pd.DataFrame(daily_returns_analysis), selected_strategy, risk_free_rate, risk_model)
            except:
                opt_weights = np.array([1/n_assets_opt] * n_assets_opt)
            
            df_weights = pd.DataFrame({
                'Asset': df_prices.columns,
                'Weight': opt_weights
            }).sort_values(by='Weight', ascending=False)
            
            # Filter zero weights for display
            df_weights_display = df_weights[df_weights['Weight'] > 0]
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.dataframe(df_weights_display.style.format({'Weight': '{:.2%}'}), hide_index=True)
            with col2:
                fig_pie = px.pie(df_weights_display, values='Weight', names='Asset', title="Portfolio Allocation")
                st.plotly_chart(fig_pie, use_container_width=True)

        with tab4:
            st.subheader("Backtest Performance (Walk-Forward Optimization)")
            st.write(f"**Strategy**: Rebalance every {rebalance_days} days | Lookback: {lookback_period} days | Objective: {selected_strategy}")
            st.caption(f"Backtest Period: {bt_start_date} to {bt_end_date}")
            
            # Slice for Backtest: [bt_start_date - lookback, bt_end_date]
            # We need lookback days BEFORE bt_start_date to calculate the first rebalance weights AT bt_start_date
            bt_slice_start = pd.to_datetime(bt_start_date) - timedelta(days=int(lookback_period) * 2) # Buffer
            
            # Ensure slicing doesn't go out of bounds of fetched data
            df_bt = df_prices.loc[df_prices.index <= pd.to_datetime(bt_end_date)]
            df_bt = df_bt.loc[df_bt.index >= bt_slice_start]
            
            daily_returns = df_bt.pct_change().dropna()
            
            # Further refinement: We want the backtest output to START at bt_start_date
            # The backtest_portfolio function handles "lookback" internally. 
            # If we pass data starting from (bt_start - lookback), the first rebalance happens at `lookback` index (which is ~bt_start)
            
            # Let's find the index location closest to (bt_start_date - lookback)
            # Actually, `backtest_portfolio` iterates from `lookback` to end.
            # So if we want the first result at `bt_start_date`, we should provide data starting at `bt_start_date - lookback`.
            
            target_start_idx = df_bt.index.searchsorted(pd.to_datetime(bt_start_date))
            # We need `lookback` days before this target index effectively.
            # Simpler approach: Just pass the whole `daily_returns` from the sliced df_bt, 
            # and rely on the fact that we sliced it reasonably. 
            # But specific start date control is tricky with simple slicing.
            # Let's trust `backtest_portfolio` logic: it starts at `lookback`.
            # So if input data starts at T, first rebalance is at T + lookback.
            # We want first rebalance at `bt_start_date`.
            # So Input Data Start should be approx `bt_start_date - lookback`.
            
            # Re-slice strictly:
            req_start = pd.to_datetime(bt_start_date) - timedelta(days=int(lookback_period) + 5) # +5 for weekend buffer
            daily_returns = df_prices.loc[(df_prices.index >= req_start) & (df_prices.index <= pd.to_datetime(bt_end_date))].pct_change().dropna()

            if len(daily_returns) < lookback_period + 1:
                st.warning(f"Not enough data ({len(daily_returns)} days) for lookback period ({lookback_period} days) within the selected backtest range. Please extend the Backtest data fetch range or check data availability.")
            else:
                with st.spinner(f"Running backtest ({selected_strategy} | {risk_model})..."):
                    bt_res, bt_weights, err = backtest_portfolio(daily_returns, int(lookback_period), int(rebalance_days), risk_free_rate, selected_strategy, risk_model)
                
                if err:
                    st.error(err)
                elif bt_res is not None:
                    # Truncate results to match requested user start date exactly (for display)
                    bt_res = bt_res.loc[bt_res.index >= pd.to_datetime(bt_start_date)]
                    
                    if bt_res.empty:
                        st.warning("Backtest result is empty after date filtering. Adjust dates.")
                    else:
                        # Cumulative Returns
                        # 1. Strategy
                        bt_cum_ret = (1 + bt_res).cumprod()
                        bt_cum_ret.columns = ['Backtest Strategy']
                        
                        # 2. Equal Weight Benchmark
                        # Re-calculate benchmark on the exact same sliced index
                        sliced_returns = daily_returns.loc[bt_res.index] # Align with truncated result
                        
                        n_assets_bench = len(sliced_returns.columns)
                        eq_weights = np.array([1/n_assets_bench] * n_assets_bench)
                        benchmark_ret = sliced_returns.dot(eq_weights)
                        eq_bench_cum_ret = (1 + benchmark_ret).cumprod()
                        eq_bench_cum_ret.name = 'Equal Weight Benchmark'
                        
                        # 3. S&P 500 Benchmark (SPY)
                        spy_cum_ret = None
                        try:
                            # Fetch or use existing SPY
                            spy_df = pd.DataFrame()
                            try:
                                spy_df = yf.download("SPY", start=fetch_start, end=fetch_end, progress=False) # Use global fetch dates
                            except:
                                pass
                            
                            if spy_df.empty:
                                try: # Fallback FDR
                                     spy_df = fdr.DataReader("SPY", start=fetch_start, end=fetch_end)
                                except: pass

                            if not spy_df.empty:
                                if isinstance(spy_df.columns, pd.MultiIndex):
                                    spy_series = spy_df['Adj Close']['SPY'] if 'Adj Close' in spy_df else spy_df['Close']['SPY']
                                else:
                                    spy_series = spy_df['Adj Close'] if 'Adj Close' in spy_df else spy_df['Close']
                                
                                spy_ret = spy_series.pct_change().dropna()
                                # Align dates with truncated bt_res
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
