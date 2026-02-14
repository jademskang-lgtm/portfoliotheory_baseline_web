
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
from pypfopt import risk_models, hierarchical_portfolio, black_litterman
from datetime import datetime, timedelta
import statistics_engine
import ml_engine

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
def fetch_price_data(tickers, start_date, end_date, mismatch_action="Adjust Period"):
    """
    Fetches adjusted close prices using Hybrid approach + SQLite Caching:
    1. Check DB for existing data.
    2. Fetch missing data from API (pykrx/yfinance) and update DB.
    3. Load full synchronized data from DB.
    
    mismatch_action: "Adjust Period" (default) or "Exclude Asset"
    - Adjust Period: Keep all assets, limit common history to intersection (standard dropna).
    - Exclude Asset: Drop assets with insufficient history, keeping the full desired period for others.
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
    assets_to_drop = []
    
    # Check each column
    for col in df_aligned.columns:
        valid_idx = df_aligned[col].first_valid_index()
        # Buffer: Allow 7 days of missing data at start without flagging (holidays/minor mismatch)
        if valid_idx and valid_idx > req_start_ts + timedelta(days=7): 
             late_assets.append(f"{col} (starts {valid_idx.date()})")
             assets_to_drop.append(col)
    
    if late_assets:
        if mismatch_action == "Exclude Asset":
            st.warning(f"⚠️ Excluding the following assets due to insufficient history (Action: Exclude):\n" + "\n".join([f"- {a}" for a in late_assets[:10]]))
            df_aligned = df_aligned.drop(columns=assets_to_drop)
        else:
            # Adjust Period (Default)
            st.warning(f"⚠️ The following assets have insufficient history, limiting the ANALYSIS PERIOD (Action: Adjust):\n" + "\n".join([f"- {a}" for a in late_assets[:10]]) + ("\n...and more" if len(late_assets) > 10 else ""))

    # Drop rows at the beginning where data is missing (e.g. earlier start date than asset IPO or first alignment)
    df_aligned = df_aligned.dropna()
    
    return df_aligned

# --- Sidebar ---
st.sidebar.title("Asset Selection (v2)")

# Global Config
enable_dvanced_mode = st.sidebar.checkbox("Enable Advanced Mode", value=False, help="Show ML, Black-Litterman, and HRP features.")

# Start Form
st.sidebar.subheader("Universe Selection (Interactive)")
col_u1, col_u2 = st.sidebar.columns(2)
select_all_kospi_100 = col_u1.checkbox("Select All KOSPI 100", value=False)
select_all_nasdaq_100 = col_u2.checkbox("Select All NASDAQ 100", value=False)
select_core_assets = st.sidebar.checkbox("Select Core Assets (Important)", value=False, help="Selects the pre-defined important assets (KR/US/Indices).")

# Prepare Defaults based on Universe Selection
kr_stocks_df = get_kr_stocks_cached()
us_stocks_df = get_us_stocks_cached()
indices_config = shared_indices_config

# 1. KR Defaults
default_kr = []
if select_core_assets:
    default_kr.extend(kr_stocks_df['Display'].tolist())

if select_all_kospi_100:
    from asset_config import get_kospi_100_list
    k100 = get_kospi_100_list()
    if not k100.empty:
        k100_items = [f"{row['Name']} ({row['Code']})" for _, row in k100.iterrows()]
        default_kr.extend(k100_items)

default_kr = list(set(default_kr))

# 2. US Defaults
default_us = []
if select_core_assets:
    default_us.extend(us_stocks_df['Display'].tolist())

if select_all_nasdaq_100:
    from asset_config import get_nasdaq_100_list
    n100 = get_nasdaq_100_list()
    if not n100.empty:
        n100_items = [f"{row['Name']} ({row['Symbol']})" for _, row in n100.iterrows()]
        default_us.extend(n100_items)
        
default_us = list(set(default_us))

# 3. Indices Defaults
default_indices = []
indices_options = [x[0] for x in indices_config] # Labels
if select_core_assets:
    default_indices = indices_options

with st.sidebar.form("analysis_config"):
    # 1. Date Range & Reference
    # lookback_period moved here as it defines the window for Tabs 1-3
    lookback_period = st.number_input("Lookback Period (Days)", min_value=60, value=252, help="Days of past data to use for analysis (Tabs 1-3) relative to Reference Date.")
    ref_date = st.date_input("Reference Date", datetime.now())

    # Calculate start_date internally to ensure enough history for backtest + lookback
    fetch_days = max(365 * 3, lookback_period * 2) 
    start_date = ref_date - timedelta(days=fetch_days)
    end_date = ref_date # End date is the reference date

    mismatch_action = st.radio(
        "Insufficient History Action",
        options=["Adjust Period", "Exclude Asset"],
        index=0,
        help="Adjust Period: Shorten analysis to common history.\nExclude Asset: Drop assets with short history."
    )

    # 2. KR Stocks
    st.subheader("Korean Stocks")
    
    # Ensure options include these new items (for KOSPI 100)
    kr_options = kr_stocks_df['Display'].tolist()
    missing_kr = [x for x in default_kr if x not in kr_options]
    if missing_kr:
        kr_options.extend(missing_kr)
    
    # Use dynamic key to force update when universe selection changes
    key_kr = f"kr_sel_{select_core_assets}_{select_all_kospi_100}"
    selected_kr_options = st.multiselect(
        "Search & Select KR Stocks",
        options=kr_options,
        default=default_kr,
        key=key_kr
    )
    
    selected_kr_tickers = []
    for option in selected_kr_options:
        # If item is in original curated list, use that metadata
        if option in kr_stocks_df['Display'].values:
            row = kr_stocks_df[kr_stocks_df['Display'] == option].iloc[0]
            selected_kr_tickers.append({'symbol': row['Code'], 'source': 'KRX', 'name': row['Name']})
        else:
            # It's from KOSPI 100 expansion (format: Name (Code))
            try:
                name = option.split(' (')[0]
                code = option.split('(')[1].replace(')', '')
                selected_kr_tickers.append({'symbol': code, 'source': 'KRX', 'name': name})
            except:
                pass

    # 3. US Stocks
    st.subheader("US Stocks")
    
    # Ensure options include these new items (for NASDAQ 100)
    us_options = us_stocks_df['Display'].tolist() if not us_stocks_df.empty else []
    missing_us = [x for x in default_us if x not in us_options]
    if missing_us:
        us_options.extend(missing_us)

    key_us = f"us_sel_{select_core_assets}_{select_all_nasdaq_100}"
    selected_us_options = st.multiselect(
        "Search & Select US Stocks",
        options=us_options,
        default=default_us,
        key=key_us
    )
    
    selected_us_tickers = []
    # Helper to find symbol from display string logic
    def parse_us_display(disp):
        # Format: Name (Symbol) or Industry | Symbol - Name
        try:
            if ' | ' in disp:
                # Industry | Symbol - Name
                # We need Symbol. 
                # Symbol is between " | " and " - "
                parts = disp.split(' | ')[1].split(' - ')
                return parts[0]
            else:
                 # Name (Symbol)
                return disp.split('(')[-1].replace(')', '')
        except:
            return disp
            
    for option in selected_us_options:
        sym = parse_us_display(option)
        selected_us_tickers.append({'symbol': sym, 'source': 'YF', 'name': sym})

    # Custom US Input
    custom_us = st.text_input("Add Custom US Tickers (comma separated)", value="")
    if custom_us:
        for t in custom_us.split(','):
            t = t.strip().upper()
            if t:
                selected_us_tickers.append({'symbol': t, 'source': 'YF', 'name': t})

    # 4. Indices
    st.subheader("Market Indices")
    
    key_idx = f"idx_sel_{select_core_assets}"
    selected_indices_labels = st.multiselect(
        "Select Market Indices",
        options=indices_options,
        default=default_indices,
        key=key_idx
    )
    
    selected_indices = []
    for label in selected_indices_labels:
        # Find config tuple
        # indices_config = [(label, symbol, source), ...]
        match = next((x for x in indices_config if x[0] == label), None)
        if match:
             selected_indices.append({'symbol': match[1], 'source': match[2], 'name': match[0]})

    # 5. Parameters & Strategies
    st.subheader("Parameters")
    risk_free_rate = st.number_input("Risk-Free Rate (%)", value=3.5, step=0.1) / 100
    
    # Strategy Options
    strategies = ["Max Sharpe", "Risk Parity", "Maximum Diversification", "Minimum CVaR"]
    if enable_dvanced_mode:
        strategies.append("HRP (Hierarchical Risk Parity)")
        strategies.append("ML-BlackLitterman")
        
    selected_strategy = st.selectbox("Optimization Strategy", strategies)
    
    risk_model = st.selectbox(
        "Risk Model",
        ["Sample Covariance", "Ledoit-Wolf Shrinkage"],
        help="Ledoit-Wolf reduces noise."
    )
    
    use_ml_returns = False
    if enable_dvanced_mode:
        use_ml_returns = st.checkbox("Use ML Predicted Returns (for MPT)", value=False, help="Replace historical mean returns with ML predictions.")

    # 6. Backtest Config
    st.subheader("Backtest Configuration")
    rebalance_freq = st.selectbox("Rebalance Frequency", options=["Monthly (20 days)", "Quarterly (60 days)", "Yearly (252 days)"], index=1)
    
    rebalance_days_map = {
        "Monthly (20 days)": 20,
        "Quarterly (60 days)": 60,
        "Yearly (252 days)": 252
    }
    rebalance_days = rebalance_days_map[rebalance_freq]

    bt_start_date = st.date_input("Backtest Start Date", datetime.now() - timedelta(days=365))
    bt_end_date = st.date_input("Backtest End Date", datetime.now())

    if bt_start_date >= bt_end_date:
        st.error("Backtest Start Date must be before End Date.")

    # RUN BUTTON
    run_analysis_btn = st.form_submit_button("Run Analysis", type="primary")

if run_analysis_btn:
    st.session_state['run_analysis'] = True


# --- Main Logic ---

st.title("Portfolio Theory Simulation")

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

def optimize_portfolio(returns_df, strategy, rf_rate, risk_model="Sample Covariance", prediction_dict=None):
    """
    Optimizes portfolio weights based on the selected strategy.
    strategies: 'Max Sharpe', 'Risk Parity', 'Maximum Diversification', 'Minimum CVaR', 'HRP', 'ML-BlackLitterman'
    """
    n_assets = len(returns_df.columns)
    mu = returns_df.mean() * 252
    
    # Helper for HRP
    if strategy == "HRP (Hierarchical Risk Parity)":
        try:
            hrp = hierarchical_portfolio.HRPOpt(returns_df)
            weights = hrp.optimize()
            # Clean weights (OrderedDict to list/array aligned with columns)
            clean_weights = {}
            for col in returns_df.columns:
                clean_weights[col] = weights.get(col, 0.0)
            return np.array(list(clean_weights.values()))
        except Exception as e:
            # st.warning(f"HRP Failed: {e}")
            return np.array([1/n_assets] * n_assets)

    if strategy == "ML-BlackLitterman":
        if prediction_dict is None:
            # Fallback if no predictions provided
            strategy = "Max Sharpe" 
        else:
            try:
                # Use our statistics engine wrapper
                proxy_prices = returns_df.add(1).cumprod()
                w_bl = statistics_engine.get_black_litterman_weights(
                    proxy_prices, 
                    risk_free_rate=rf_rate, 
                    viewing_method='ML', 
                    prediction_dict=prediction_dict
                )
                if w_bl:
                    # Clean and align
                    clean_weights = {}
                    for col in returns_df.columns:
                        clean_weights[col] = w_bl.get(col, 0.0)
                    return np.array(list(clean_weights.values()))
            except Exception as e:
                # st.warning(f"ML-BL Failed: {e}")
                pass
            # Fallback
            strategy = "Max Sharpe"

    # Standard Mean-Variance Strategies
    try:
        cov = calculate_covariance(returns_df, risk_model)
    except Exception as e:
        cov = returns_df.cov() * 252
    
    # Constraints & Bounds
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for _ in range(n_assets))
    init_guess = np.array([1/n_assets] * n_assets)
    
    # Optional: Use ML predictions for mu if provided (and not BL strategy)
    if prediction_dict and strategy != "ML-BlackLitterman":
        # Align mu with columns
        ml_mu = []
        for col in returns_df.columns:
            ml_mu.append(prediction_dict.get(col, mu[col]))
        mu = np.array(ml_mu)

    try:
        if strategy == "Max Sharpe":
            def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
                p_ret = np.sum(mean_returns * weights)
                p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                return -(p_ret - risk_free_rate) / p_vol
            
            result = sco.minimize(neg_sharpe_ratio, init_guess, args=(mu, cov, rf_rate),
                                method='SLSQP', bounds=bounds, constraints=constraints)
                                
        elif strategy == "Risk Parity":
            def risk_parity_obj(weights, cov_matrix):
                port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                risk_contributions = weights * np.dot(cov_matrix, weights) / port_vol
                target_risk = port_vol / len(weights)
                return np.sum((risk_contributions - target_risk)**2)
                
            result = sco.minimize(risk_parity_obj, init_guess, args=(cov,),
                                method='SLSQP', bounds=bounds, constraints=constraints)

        elif strategy == "Maximum Diversification":
            vol_vec = np.sqrt(np.diag(cov))
            def neg_diversification_ratio(weights, cov_matrix, vol_vector):
                w_avg_vol = np.dot(weights, vol_vector)
                port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                return - (w_avg_vol / port_vol)
                
            result = sco.minimize(neg_diversification_ratio, init_guess, args=(cov, vol_vec),
                                method='SLSQP', bounds=bounds, constraints=constraints)

        elif strategy == "Minimum CVaR":
            def cvar_obj(weights, returns_data):
                port_rets = returns_data.dot(weights)
                cutoff_index = int(len(port_rets) * 0.05)
                if cutoff_index == 0: cutoff_index = 1
                worst_rets = port_rets.nsmallest(cutoff_index)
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
def backtest_portfolio(returns_df, lookback, rebalance_period, rf_rate, strategy="Max Sharpe", risk_model="Sample Covariance", use_ml=False, macro_data=None):
    """
    Simulates periodic rebalancing using ONLY past data (No Look-Ahead Bias).
    """
    n_assets = len(returns_df.columns)
    n_days = len(returns_df)
    
    # We need at least lookback + 1 days
    if n_days < lookback + 1:
        return None, None, "Not enough data for the specified lookback period."

    # Portfolio values
    portfolio_daily_returns = []
    dates = []
    
    # To recording
    weights_record = []
    rebalance_dates = []
    
    current_day = lookback
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    while current_day < n_days:
        # 1. Training Window (Past Data)
        train_returns = returns_df.iloc[current_day - lookback : current_day]
        
        # ML Predictions (Walk-Forward)
        prediction_dict = None
        if use_ml or strategy == "ML-BlackLitterman":
            ml_lookback = lookback * 2
            ml_start = max(0, current_day - ml_lookback)
            ml_train_returns = returns_df.iloc[ml_start : current_day]
            
            # Slice macro data if exists
            curr_date = returns_df.index[current_day]
            sliced_macro = None
            if macro_data is not None:
                    sliced_macro = macro_data.loc[macro_data.index < curr_date]

            try:
                prediction_dict, _ = ml_engine.train_and_predict_returns(ml_train_returns, sliced_macro)
            except:
                pass
        
        # 2. Optimize Weights
        weights = optimize_portfolio(train_returns, strategy, rf_rate, risk_model, prediction_dict)
        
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

# --- Main Logic Execution ---
if st.session_state.get('run_analysis', False):
    
    st.title(f"Portfolio Theory Simulation {'(v2 Advanced)' if enable_dvanced_mode else ''}")
    
    # Combine all selected assets
    all_assets = selected_kr_tickers + selected_us_tickers + selected_indices
    
    if not all_assets:
        st.warning("Please select assets in the sidebar and click 'Run Analysis'.")
    else:
        # Calculate required fetch range covering both Analysis and Backtest
        analysis_start = pd.to_datetime(ref_date) - timedelta(days=int(lookback_period) * 2) 
        bt_start_needed = pd.to_datetime(bt_start_date) - timedelta(days=int(lookback_period) * 2)
        
        fetch_start = min(analysis_start, bt_start_needed)
        fetch_end = max(pd.to_datetime(ref_date), pd.to_datetime(bt_end_date))

        with st.spinner("Fetching Asset Data..."):
            df_fetched = fetch_price_data(all_assets, fetch_start, fetch_end, mismatch_action)
        
        if df_fetched.empty:
            st.error("No data fetched. Please check your asset selection.")
        else:
            df_prices = df_fetched.dropna(axis=1, how='all').dropna()
            
            # --- Advanced Mode Pre-calculation ---
            macro_data = None
            prediction_dict_static = None
            ml_metrics_static = None
            adf_results = None
            
            if enable_dvanced_mode:
                with st.spinner("Fetching Macro Data & Running AI/Stats Engine..."):
                    # 1. Macro Data
                    macro_data = ml_engine.fetch_macro_data(fetch_start, fetch_end)
                    
                    # 2. ADF Tests (Standard Diagnostics)
                    # Run on Analysis Window Data
                    if len(df_prices) > lookback_period:
                        df_analysis_raw = df_prices.iloc[-int(lookback_period):]
                    else:
                        df_analysis_raw = df_prices
                    
                    adf_results = {}
                    for col in df_analysis_raw.columns:
                        p_val = statistics_engine.perform_adf_test(df_analysis_raw[col].pct_change().dropna())
                        adf_results[col] = p_val
                    
                    # 3. ML Training (for Static Optimization)
                    # 3. ML Training (for Static Optimization)
                    if use_ml_returns or selected_strategy == "ML-BlackLitterman":
                        prediction_dict_static, ml_metrics_static = ml_engine.train_and_predict_returns(df_analysis_raw, macro_data)


            # --- Tabs ---
            tab_names = ["Asset Analysis", "Efficient Frontier", "Portfolio Optimization", "Backtest Results"]
            if enable_dvanced_mode:
                tab_names.append("Statistical Diagnostics (v2)")
            
            tabs = st.tabs(tab_names)
            
            # Need data for tabs
            if len(df_prices) > lookback_period:
                df_analysis = df_prices.iloc[-int(lookback_period):]
            else:
                df_analysis = df_prices
            
            st.caption(f"Analysis Window: Last {len(df_analysis)} days ending {ref_date.strftime('%Y-%m-%d')}")

            # TAB 1: Asset Analysis
            with tabs[0]:
                st.subheader("Price History")
                norm_data = df_analysis / df_analysis.iloc[0] * 100
                st.line_chart(norm_data)
                
                st.subheader("Correlation Matrix")
                daily_returns_analysis = df_analysis.pct_change().dropna()
                corr = daily_returns_analysis.corr()
                fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r')
                st.plotly_chart(fig_corr)

            # TAB 2: Efficient Frontier
            with tabs[1]:
                st.subheader("Efficient Frontier Simulation")
                daily_returns_analysis = df_analysis.pct_change().dropna()
                mean_returns = daily_returns_analysis.mean() * 252
                cov_matrix = daily_returns_analysis.cov() * 252
                n_assets_sim = len(daily_returns_analysis.columns)
                
                # Simulation
                num_portfolios = 3000
                results = np.zeros((3, num_portfolios))
                
                for i in range(num_portfolios):
                    weights = np.random.random(n_assets_sim)
                    weights /= np.sum(weights)
                    
                    p_return = np.sum(mean_returns * weights)
                    p_std_dev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                    
                    results[0,i] = p_std_dev
                    results[1,i] = p_return
                    results[2,i] = (p_return - risk_free_rate) / p_std_dev
                
                results_frame = pd.DataFrame(results.T, columns=['Volatility', 'Return', 'Sharpe'])
                max_sharpe_port = results_frame.iloc[results_frame['Sharpe'].idxmax()]
                min_vol_port = results_frame.iloc[results_frame['Volatility'].idxmin()]
                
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
                fig.update_layout(xaxis_title="Annualized Volatility", yaxis_title="Annualized Return")
                st.plotly_chart(fig)

            # TAB 3: Optimization
            with tabs[2]:
                st.subheader(f"Strategy: {selected_strategy}")
                if enable_dvanced_mode and selected_strategy == "HRP (Hierarchical Risk Parity)" and len(df_analysis.columns) > 100:
                    st.success("HRP is recommended for large universes (>100 assets) due to stability.")
                if len(df_analysis.columns) > 100 and selected_strategy != "HRP (Hierarchical Risk Parity)":
                    st.warning("Selected >100 assets. Standard optimization may be unstable. Consider using HRP.")

                daily_returns_analysis = df_analysis.pct_change().dropna()
                
                try:
                    opt_weights = optimize_portfolio(
                        pd.DataFrame(daily_returns_analysis), 
                        selected_strategy, 
                        risk_free_rate, 
                        risk_model,
                        prediction_dict=prediction_dict_static
                    )
                except Exception as e:
                    st.error(f"Optimization Failed: {e}")
                    opt_weights = np.array([0]*len(daily_returns_analysis.columns))
                
                df_weights = pd.DataFrame({
                    'Asset': df_prices.columns,
                    'Weight': opt_weights
                }).sort_values(by='Weight', ascending=False)
                
                df_weights_display = df_weights[df_weights['Weight'] > 0]
                
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.dataframe(df_weights_display.style.format({'Weight': '{:.2%}'}), hide_index=True)
                with col2:
                    fig_pie = px.pie(df_weights_display, values='Weight', names='Asset', title="Allocation")
                    st.plotly_chart(fig_pie, use_container_width=True)

            # TAB 4: Backtest
            with tabs[3]:
                st.subheader("Walk-Forward Backtest")
                st.caption(f"Period: {bt_start_date} to {bt_end_date}")
                
                bt_slice_start = pd.to_datetime(bt_start_date) - timedelta(days=int(lookback_period) * 2)
                
                # Slice data
                df_bt = df_prices.loc[(df_prices.index <= pd.to_datetime(bt_end_date)) & (df_prices.index >= bt_slice_start)]
                daily_returns_bt = df_bt.pct_change().dropna()
                
                req_start = pd.to_datetime(bt_start_date) - timedelta(days=int(lookback_period) + 5)
                daily_returns_bt_strict = df_prices.loc[(df_prices.index >= req_start) & (df_prices.index <= pd.to_datetime(bt_end_date))].pct_change().dropna()

                if len(daily_returns_bt_strict) < lookback_period + 1:
                    st.warning("Not enough data for backtest lookback.")
                else:
                    with st.spinner("Running Backtest..."):
                        bt_res, bt_weights, err = backtest_portfolio(
                            daily_returns_bt_strict, 
                            int(lookback_period), 
                            int(rebalance_days), 
                            risk_free_rate, 
                            selected_strategy, 
                            risk_model,
                            use_ml=use_ml_returns,
                            macro_data=macro_data
                        )
                    
                    if err: st.error(err)
                    elif bt_res is not None:
                        # Truncate and Display (Copying allow-truncation logic from v1)
                        bt_res = bt_res.loc[bt_res.index >= pd.to_datetime(bt_start_date)]
                        if not bt_res.empty:
                            bt_cum = (1 + bt_res).cumprod()
                            bt_cum.columns = ['Strategy']
                            
                            # Benchmark (Equal Weight)
                            sliced_rets = daily_returns_bt_strict.loc[bt_res.index]
                            n_a = len(sliced_rets.columns)
                            bm_ret = sliced_rets.dot(np.array([1/n_a]*n_a))
                            bm_cum = (1 + bm_ret).cumprod()
                            bm_cum.name = 'Equal Weight'
                            
                            combined = pd.concat([bt_cum, bm_cum], axis=1)
                            
                            # --- Performance Metrics ---
                            def calc_metrics(series):
                                total_ret = (series.iloc[-1] - series.iloc[0]) / series.iloc[0]
                                days = (series.index[-1] - series.index[0]).days
                                cagr = (series.iloc[-1] / series.iloc[0]) ** (365/days) - 1 if days > 0 else 0
                                
                                # Daily returns for vol/sharpe
                                daily_ret = series.pct_change().dropna()
                                vol = daily_ret.std() * np.sqrt(252)
                                sharpe = (daily_ret.mean() * 252 - risk_free_rate) / vol if vol > 0 else 0
                                
                                # MDD
                                roll_max = series.cummax()
                                drawdowns = (series - roll_max) / roll_max
                                mdd = drawdowns.min()
                                
                                return {
                                    'Total Return': total_ret,
                                    'CAGR': cagr,
                                    'Volatility': vol,
                                    'Max Drawdown': mdd,
                                    'Sharpe Ratio': sharpe
                                }

                            try:
                                met_strat = calc_metrics(bt_cum['Strategy'])
                                met_bm = calc_metrics(bm_cum['Equal Weight'])
                                
                                df_metrics = pd.DataFrame([met_strat, met_bm], index=['Strategy', 'Equal Weight'])
                                
                                st.subheader("Performance Summary")
                                st.dataframe(df_metrics.style.format({
                                    'Total Return': '{:.2%}',
                                    'CAGR': '{:.2%}',
                                    'Volatility': '{:.2%}',
                                    'Max Drawdown': '{:.2%}',
                                    'Sharpe Ratio': '{:.2f}'
                                }), use_container_width=True)
                            except Exception as e:
                                st.error(f"Error calculating metrics: {e}")

                            st.line_chart(combined)
                            
                            # Weights Chart
                            if bt_weights is not None and not bt_weights.empty:
                                    # Stacked Area
                                    w_reset = bt_weights.reset_index().rename(columns={'index':'Date'}).melt(id_vars='Date', var_name='Asset', value_name='Weight')
                                    st.plotly_chart(px.area(w_reset, x='Date', y='Weight', color='Asset', title="Historical Allocations"))
                                    
                                    st.subheader("Weight History")
                                    st.dataframe(bt_weights.style.format("{:.2%}"), use_container_width=True)

            # TAB 5: Advanced Diagnostics
            if enable_dvanced_mode:
                with tabs[4]:
                    st.subheader("Statistical Diagnostics (ADF Test)")
                    if adf_results:
                        df_adf = pd.DataFrame.from_dict(adf_results, orient='index', columns=['ADF p-value'])
                        df_adf['Stationary'] = df_adf['ADF p-value'] < 0.05
                        
                        st.write("Augmented Dickey-Fuller Test Results (Null Hypothesis: Non-Stationary)")
                        st.dataframe(df_adf.style.map(lambda v: 'color: red;' if v > 0.05 else 'color: green;', subset=['ADF p-value']))
                        
                        fig_adf = px.bar(df_adf, x=df_adf.index, y='ADF p-value', color='Stationary', title="Stationarity of Asset Returns")
                        fig_adf.add_hline(y=0.05, line_dash="dash", line_color="red")
                        st.plotly_chart(fig_adf)
                    
                    st.markdown("---")
                    st.subheader("ML Predictions & Accuracy")
                    if prediction_dict_static:
                        c1, c2 = st.columns(2)
                        with c1:
                            st.write("Predicted Annual Return")
                            df_pred = pd.DataFrame.from_dict(prediction_dict_static, orient='index', columns=['Predicted Annual Return'])
                            st.bar_chart(df_pred)
                        with c2:
                            if ml_metrics_static:
                                st.write("Model Accuracy (Test Set)")
                                df_metrics = pd.DataFrame.from_dict(ml_metrics_static, orient='index')
                                st.dataframe(df_metrics.style.format("{:.4f}").background_gradient(cmap='RdYlGn', subset=['Directional Accuracy']), use_container_width=True)

else:
    st.info("👈 Please configure your portfolio in the sidebar and click **Run Analysis**.") 

