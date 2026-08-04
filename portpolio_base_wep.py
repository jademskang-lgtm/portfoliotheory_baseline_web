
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

# Page Configuration
st.set_page_config(
    page_title="Portfolio Theory Web App",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Utilities & Data Cache ---

from asset_config import get_kr_stock_list, get_us_stock_list, indices_config as shared_indices_config, get_kospi_50_list, get_kospi_100_list, get_nasdaq_100_list

def get_kr_stocks_cached():
    return get_kr_stock_list()

def get_us_stocks_cached():
    return get_us_stock_list()

@st.cache_data
def fetch_single_series(symbol, source, start_date, end_date):
    """
    Fetches price series directly from pykrx, yfinance, or FDR without DatabaseManager.
    """
    str_start = start_date.strftime("%Y%m%d")
    str_end = end_date.strftime("%Y%m%d")
    fetched_series = None

    # KRX via pykrx
    if source in ['KRX', 'KRX_INDEX'] or (str(symbol).isdigit() and len(str(symbol)) == 6) or symbol in ['1001', '2001']:
        try:
            if symbol in ['1001', '2001']:
                df = stock.get_index_ohlcv(str_start, str_end, str(symbol))
            else:
                df = stock.get_market_ohlcv(str_start, str_end, str(symbol))
            if not df.empty and '종가' in df.columns:
                fetched_series = df['종가']
                fetched_series.index.name = 'Date'
        except Exception:
            pass

    # US/Global via yfinance
    if fetched_series is None:
        try:
            df = yf.download(symbol, start=start_date, end=end_date + timedelta(days=1), progress=False)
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
            df = fdr.DataReader(symbol, start_date, end_date)
            if not df.empty:
                fetched_series = df['Adj Close'] if 'Adj Close' in df else df['Close']
        except Exception:
            pass

    if fetched_series is not None and not fetched_series.empty:
        fetched_series.index = pd.to_datetime(fetched_series.index)
        fetched_series = fetched_series.sort_index()
        # Remove timezone if any
        if fetched_series.index.tz is not None:
            fetched_series.index = fetched_series.index.tz_localize(None)
        return fetched_series
    return pd.Series(dtype=float)

@st.cache_data
def fetch_price_data(tickers, start_date, end_date, mismatch_action="Adjust Period"):
    """
    Fetches synchronized price DataFrame for requested tickers directly from APIs.
    """
    combined_dict = {}
    
    for ticker_info in tickers:
        symbol = ticker_info['symbol']
        name = ticker_info.get('name', symbol)
        source = ticker_info.get('source', 'AUTO')
        
        s = fetch_single_series(symbol, source, start_date, end_date)
        if not s.empty:
            combined_dict[name] = s

    if not combined_dict:
        return pd.DataFrame()

    df_combined = pd.DataFrame(combined_dict)
    df_aligned = df_combined.ffill()

    req_start_ts = pd.to_datetime(start_date)
    late_assets = []
    assets_to_drop = []

    for col in df_aligned.columns:
        valid_idx = df_aligned[col].first_valid_index()
        if valid_idx and valid_idx > req_start_ts + timedelta(days=7):
            late_assets.append(f"{col} (starts {valid_idx.date()})")
            assets_to_drop.append(col)

    if late_assets:
        if mismatch_action == "Exclude Asset":
            st.warning(f"⚠️ Excluding the following assets due to insufficient history (Action: Exclude):\n" + "\n".join([f"- {a}" for a in late_assets[:10]]))
            df_aligned = df_aligned.drop(columns=assets_to_drop)
        else:
            st.warning(f"⚠️ The following assets have insufficient history, limiting the ANALYSIS PERIOD (Action: Adjust):\n" + "\n".join([f"- {a}" for a in late_assets[:10]]))

    df_aligned = df_aligned.dropna()
    return df_aligned

@st.cache_data
def filter_kospi_50_trend(ref_date):
    """
    KOSPI 50종목 중 5주 이동평균 상승추세 필터 (5-Week MA Trend Filter):
    1. 유니버스 KOSPI 50 종목 종가 패칭
    2. 주간 금요일 (W-FRI) 리샘플링
    3. 현재 종가가 최근 5주간 주간 종가 평균보다 높은 상승 추세(Eligible) 종목만 선택
    """
    k50 = get_kospi_50_list()
    if k50.empty:
        return []

    start_fetch = ref_date - timedelta(days=120) # 5주 MA 계산용 120일
    eligible_items = []

    for _, row in k50.iterrows():
        code = row['Code']
        name = row['Name']
        try:
            s = fetch_single_series(code, 'KRX', start_fetch, ref_date)
            if not s.empty and len(s) >= 20:
                weekly_s = s.resample('W-FRI').last().dropna()
                if len(weekly_s) >= 5:
                    ma5 = weekly_s.rolling(window=5).mean()
                    latest_price = s.iloc[-1]
                    latest_ma5 = ma5.iloc[-1]
                    if latest_price > latest_ma5:
                        eligible_items.append(f"{name} ({code})")
        except Exception:
            pass

    return eligible_items

@st.cache_data
def filter_kospi_100_trend(ref_date):
    """
    KOSPI 100종목 중 5주 이동평균 상승추세 필터 (5-Week MA Trend Filter):
    1. 유니버스 KOSPI 100 종목 종가 패칭
    2. 주간 금요일 (W-FRI) 리샘플링
    3. 현재 종가가 최근 5주간 주간 종가 평균보다 높은 상승 추세(Eligible) 종목만 선택
    """
    k100 = get_kospi_100_list()
    if k100.empty:
        return []

    start_fetch = ref_date - timedelta(days=120) # 5주 MA 계산용 120일
    eligible_items = []

    for _, row in k100.iterrows():
        code = row['Code']
        name = row['Name']
        try:
            s = fetch_single_series(code, 'KRX', start_fetch, ref_date)
            if not s.empty and len(s) >= 20:
                weekly_s = s.resample('W-FRI').last().dropna()
                if len(weekly_s) >= 5:
                    ma5 = weekly_s.rolling(window=5).mean()
                    latest_price = s.iloc[-1]
                    latest_ma5 = ma5.iloc[-1]
                    if latest_price > latest_ma5:
                        eligible_items.append(f"{name} ({code})")
        except Exception:
            pass

    return eligible_items

def allocate_integer_shares(weights_dict, latest_prices_dict, total_investment, tolerance_mode="both (±5%)"):
    """
    5단계: 매수 주식 수량 계산기 (Integer Share Allocation with Feasibility Guard)
    알고리즘:
    - 초기 바닥 할당: 각 종목 목표 금액(Total * w_i) / P_i 내림 정수 값
    - 상한 제약 방어 (Feasibility Guard): 1주 추가 시 지출 총액이 허용 오차 최대치(Total * (1 + max_err))를 넘지 못하도록 엄격 제어
    """
    if "plus" in tolerance_mode:
        min_err, max_err = 0.00, 0.05
    elif "minus" in tolerance_mode:
        min_err, max_err = -0.05, 0.00
    else: # both (±5%)
        min_err, max_err = -0.05, 0.05

    valid_assets = [a for a, w in weights_dict.items() if w > 0.0001 and latest_prices_dict.get(a, 0) > 0]
    if not valid_assets:
        return None

    # Maximum spending allowed based on tolerance mode
    max_spent_allowed = total_investment * (1 + max_err)

    # Initial floor allocation
    shares = {}
    skipped_expensive = []

    for a in valid_assets:
        price = latest_prices_dict[a]
        if price > total_investment:
            shares[a] = 0
            skipped_expensive.append((a, price))
        else:
            target_cash = total_investment * weights_dict[a]
            shares[a] = int(target_cash // price)

    max_iters = 2000
    for _ in range(max_iters):
        current_spent = sum(shares[a] * latest_prices_dict[a] for a in valid_assets)
        err_rate = (current_spent - total_investment) / total_investment

        if min_err <= err_rate <= max_err:
            break

        if err_rate < min_err:
            best_asset = None
            min_diff = 999.0
            for a in valid_assets:
                price = latest_prices_dict[a]
                # Feasibility Guard: Adding 1 share must not exceed max_spent_allowed
                if current_spent + price <= max_spent_allowed:
                    # Calculate new allocation ratio after adding 1 share
                    new_spent = current_spent + price
                    alloc_ratio = ((shares[a] + 1) * price) / new_spent
                    diff = alloc_ratio - weights_dict[a]
                    if diff < min_diff:
                        min_diff = diff
                        best_asset = a
            if best_asset:
                shares[best_asset] += 1
            else:
                # Cannot add any more shares without exceeding max allowed spending
                break
        elif err_rate > max_err:
            best_asset = None
            max_diff = -999.0
            for a in valid_assets:
                if shares[a] > 0:
                    alloc_ratio = (shares[a] * latest_prices_dict[a]) / max(current_spent, 1)
                    diff = alloc_ratio - weights_dict[a]
                    if diff > max_diff:
                        max_diff = diff
                        best_asset = a
            if best_asset:
                shares[best_asset] -= 1
            else:
                break

    final_spent = sum(shares[a] * latest_prices_dict[a] for a in valid_assets)
    final_err = (final_spent - total_investment) / total_investment

    rows = []
    for a in valid_assets:
        price = latest_prices_dict[a]
        n = shares[a]
        amt = n * price
        act_w = amt / final_spent if final_spent > 0 else 0
        rows.append({
            '종목 (Asset)': a,
            '목표 비중': f"{weights_dict[a]:.2%}",
            '현재가 (KRW)': f"{price:,.0f}" if isinstance(price, (int, float)) else str(price),
            '매수 주식 수': f"{n:,} 주",
            '매수 소진액': f"{amt:,.0f} 원",
            '실제 적용 비중': f"{act_w:.2%}"
        })

    return {
        'df': pd.DataFrame(rows),
        'total_spent': final_spent,
        'remaining_cash': total_investment - final_spent,
        'error_rate': final_err,
        'skipped_expensive': skipped_expensive
    }

# --- Sidebar ---
st.sidebar.title("Asset Selection (v3)")

# 5. Advanced Configuration
st.sidebar.subheader("Advanced Configuration")
enable_dvanced_mode = st.sidebar.checkbox("Enable Advanced Mode", value=False, help="Show ML, Black-Litterman, and HRP features.")

# ADF Filter (Sidebar)
filter_stationary = False
if enable_dvanced_mode:
    filter_stationary = st.sidebar.checkbox("Exclude Non-Stationary (ADF > 0.05)", value=False, help="Automatically remove assets that fail the stationarity test for the analysis period.")

# Start Form
st.sidebar.subheader("Universe Selection (Interactive)")
col_u1, col_u2 = st.sidebar.columns(2)
select_all_kospi_100 = col_u1.checkbox("KOSPI 100 (전체)", value=False)
select_all_nasdaq_100 = col_u2.checkbox("NASDAQ 100 (전체)", value=False)

col_u3, col_u4 = st.sidebar.columns(2)
select_kospi_50_trend = col_u3.checkbox("KOSPI 50 (5W MA Trend)", value=False, help="KOSPI 50 종목 중 현재가가 최근 5주 이동평균보다 높은 상승추세 종목 선별")
select_kospi_100_trend = col_u4.checkbox("KOSPI 100 (5W MA Trend)", value=False, help="KOSPI 100 종목 중 현재가가 최근 5주 이동평균보다 높은 상승추세 종목 선별")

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
    k100 = get_kospi_100_list()
    if not k100.empty:
        k100_items = [f"{row['Name']} ({row['Code']})" for _, row in k100.iterrows()]
        default_kr.extend(k100_items)

if select_kospi_50_trend:
    with st.spinner("Filtering KOSPI 50 by 5-Week MA Trend..."):
        filtered_k50 = filter_kospi_50_trend(datetime.now())
        if filtered_k50:
            default_kr.extend(filtered_k50)
            st.sidebar.info(f"✅ KOSPI 50 Trend Passed: {len(filtered_k50)} assets")
        else:
            st.sidebar.warning("No assets passed KOSPI 50 5-Week MA trend filter.")

if select_kospi_100_trend:
    with st.spinner("Filtering KOSPI 100 by 5-Week MA Trend..."):
        filtered_k100_trend = filter_kospi_100_trend(datetime.now())
        if filtered_k100_trend:
            default_kr.extend(filtered_k100_trend)
            st.sidebar.info(f"✅ KOSPI 100 Trend Passed: {len(filtered_k100_trend)} assets")
        else:
            st.sidebar.warning("No assets passed KOSPI 100 5-Week MA trend filter.")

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
    key_kr = f"kr_sel_{select_core_assets}_{select_all_kospi_100}_{select_kospi_50_trend}_{select_kospi_100_trend}"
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
    strategies = ["MDP (Maximum Diversification)", "Max Sharpe", "Risk Parity", "Minimum CVaR"]
    if enable_dvanced_mode:
        strategies.append("HRP (Hierarchical Risk Parity)")
        strategies.append("ML-BlackLitterman")
        
    selected_strategy = st.selectbox("Optimization Strategy", strategies)
    
    risk_model = st.selectbox(
        "Risk Model",
        ["Sample Covariance", "Ledoit-Wolf Shrinkage"],
        help="Ledoit-Wolf reduces noise."
    )
    
    # 6. Backtest Config
    st.subheader("Backtest Configuration")
    rebalance_freq = st.selectbox("Rebalance Frequency", options=["Monthly (20 days)", "Quarterly (60 days)", "Yearly (252 days)"], index=1)
    
    rebalance_days_map = {
        "Monthly (20 days)": 20,
        "Quarterly (60 days)": 60,
        "Yearly (252 days)": 252
    }
    rebalance_days = rebalance_days_map[rebalance_freq]

    # --- Dual Rebalancing (New Feature) ---
    enable_dual_rebalance = st.checkbox("Enable Dual Rebalancing (Optimization vs Maintenance)", value=False)
    
    optimization_period = rebalance_days # Default T1 = T2
    maintenance_period = rebalance_days  # Default T2 = T1
    
    if enable_dual_rebalance:
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            optimization_period = st.number_input("Optimization Period (T1 Days)", min_value=1, value=60, help="Period to run full optimization and calculate NEW target weights.")
        with col_d2:
            maintenance_period = st.number_input("Maintenance Period (T2 Days)", min_value=1, value=20, help="Period to simply rebalance back to existing target weights (no new calc).")
        
        if maintenance_period > optimization_period:
            st.warning("⚠️ Maintenance Period (T2) should typically be <= Optimization Period (T1).")
    else:
        optimization_period = rebalance_days
        maintenance_period = rebalance_days

    # --- Turnover Constraint ---
    enable_turnover_constraint = st.checkbox("Enable Turnover Constraint", value=False, help="Limit the turnover (sum of weight changes) per rebalancing to a fixed %.")
    turnover_limit = None
    if enable_turnover_constraint:
         limit_input = st.number_input("Max Turnover per Rebalance (0.0 - 1.0)", value=0.38, min_value=0.01, max_value=2.00, step=0.05, help="Example: 0.38 means max 38% total weight change.")
         turnover_limit = limit_input

    bt_start_date = st.date_input("Backtest Start Date", datetime.now() - timedelta(days=365))
    bt_end_date = st.date_input("Backtest End Date", datetime.now())

    if bt_start_date >= bt_end_date:
        st.error("Backtest Start Date must be before End Date.")

    # 7. Integer Share Allocation Mode (5단계: 매수 주식 수량 계산기)
    st.subheader("Integer Allocation Mode")
    enable_integer_allocation = st.checkbox("고급 매수 모드 (Integer Share Allocation)", value=False, help="입력한 원화 투자금액(KRW)을 오차 탐욕 조절 알고리즘을 통해 정수 주식 수량으로 변환합니다.")
    total_investment_krw = 10000000
    tolerance_mode = "both (±5%)"
    allocation_source = "포트폴리오 최적화 결과 연동"
    custom_asset_weights = {}

    if enable_integer_allocation:
        total_investment_krw = st.number_input("매수 총 금액 (KRW)", min_value=100000, value=10000000, step=1000000)
        tolerance_mode = st.selectbox("오차 허용 탐욕 조절 모드", ["both (±5%)", "plus (0 ~ +5%)", "minus (-5% ~ 0%)"])
        allocation_source = st.radio(
            "자산 및 비중 지정 방식",
            options=["포트폴리오 최적화 결과 연동", "사용자 직접 자산 선택 및 비중 지정"],
            help="최적화 모델 결과 비중을 사용할지, 원하는 자산과 비중을 직접 설정할지 선택합니다."
        )

        if allocation_source == "사용자 직접 자산 선택 및 비중 지정":
            st.markdown("**🎯 투자 대상 자산 및 비중 설정**")
            all_available_options = list(set(default_kr + default_us + default_indices))
            if not all_available_options:
                st.warning("선택 가능한 자산이 없습니다. 위 유니버스에서 자산을 먼저 선택해 주세요.")
            else:
                default_sel = all_available_options[:5] if len(all_available_options) >= 5 else all_available_options
                custom_selected = st.multiselect(
                    "매수 대상 자산 선택",
                    options=all_available_options,
                    default=default_sel
                )
                
                if custom_selected:
                    st.caption("각 자산별 목표 비중(%) 입력 (자동 100% 정규화)")
                    raw_weights = {}
                    for asset_item in custom_selected:
                        # Clean label for input
                        short_label = asset_item.split(' | ')[-1] if ' | ' in asset_item else asset_item
                        raw_w = st.number_input(f"{short_label[:14]} 비중(%)", min_value=0.0, max_value=100.0, value=100.0/len(custom_selected), step=5.0)
                        raw_weights[asset_item] = raw_w
                    
                    total_w_sum = sum(raw_weights.values())
                    if total_w_sum > 0:
                        custom_asset_weights = {k: v / total_w_sum for k, v in raw_weights.items()}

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
    Default now favors T-Distribution for Robust Estimation (User Request).
    """
    if method == "Ledoit-Wolf Shrinkage":
        # CovarianceShrinkage requires a DataFrame
        if not isinstance(returns, pd.DataFrame):
            returns = pd.DataFrame(returns)
        cs = risk_models.CovarianceShrinkage(returns, frequency=252) # Keep original frequency for LW? Or update? 
        # User stuck to specific 60d prediction logic for the main flow. 
        # If user selects LW explicitly, we might stick to standard lib or adapt. 
        # But for 'Sample' (Default), we switch to T-Dist.
        return cs.ledoit_wolf() * (60/252) # Scale to 60 days
    elif method == "T-Distribution (Robust)":
        return statistics_engine.estimate_multivariate_t_cov(returns)
    else:
        # Default or "Sample Covariance" label in UI might need update, 
        # but user asked to change the logic.
        # "Use t-distribution... instead of assuming normal distribution and using past 252d variance"
        # So we override the standard covariance calculation for the main flow.
        return statistics_engine.estimate_multivariate_t_cov(returns)

def optimize_portfolio(returns_df, strategy, rf_rate, risk_model="Sample Covariance", current_weights=None, turnover_limit=None):
    """
    Optimizes portfolio weights based on the selected strategy.
    
    returns_df: Past 252 days of LOG Returns.
    current_weights: Array of current weights (for turnover constraint).
    turnover_limit: Float (e.g., 0.30) for max allowed turnover sum(abs(w_new - w_old)).
    
    Change:
    - Mu (Expected Return): Mean of past 252d * 60 (Predict 60 days).
    - Sigma (Covariance): T-Distribution fit on past 252d -> scaled to 60 days.
    """
    n_assets = len(returns_df.columns)
    
    # 1. Expected Returns (Projected for 60 days)
    # Average Daily Log Return * 60
    mu = returns_df.mean() * 60
    
    # 2. Risk Model (Covariance for 60 days)
    # The calculate_covariance function now handles the T-Dist scaling logic.
    try:
        if risk_model == "Sample Covariance": # Map default UI choice to T-Dist
            risk_model = "T-Distribution (Robust)"
        cov = calculate_covariance(returns_df, risk_model)
    except Exception as e:
        cov = returns_df.cov() * 60 # Fallback simple scaling
    
    # Constraints & Bounds
    constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
    
    # Turnover Constraint
    if current_weights is not None and turnover_limit is not None:
        # Sum(|w_new - w_old|) <= turnover_limit
        # Scipy minimize SLSQP handles inequality (>= 0). 
        # So: turnover_limit - Sum(|w_new - w_old|) >= 0
        constraints.append({
            'type': 'ineq', 
            'fun': lambda x: turnover_limit - np.sum(np.abs(x - current_weights))
        })
    
    bounds = tuple((0, 1) for _ in range(n_assets))
    init_guess = np.array([1/n_assets] * n_assets)
    
    try:
        # Scale Risk-Free Rate to 60 days for consistency with mu/cov
        rf_60d = rf_rate * (60/252)
        
        if strategy == "Max Sharpe":
            def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
                p_ret = np.sum(mean_returns * weights)
                p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                return -(p_ret - risk_free_rate) / p_vol
            
            result = sco.minimize(neg_sharpe_ratio, init_guess, args=(mu, cov, rf_60d),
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
    except Exception as e:
        st.warning(f"Optimization failed: {e}. Defaulting to Equal Weight.")
        # print(f"DEBUG: Opt failed with {strategy}: {e}")
        weights = np.array([1/n_assets] * n_assets)
    
    # Filter small weights (< 0.01%)
    weights[weights < 0.0001] = 0.0
    if np.sum(weights) > 0:
        weights /= np.sum(weights)
    else:
        weights = np.array([1/n_assets] * n_assets)
    
    return weights

# --- Backtest Engine ---
def backtest_portfolio(returns_df, lookback, rebalance_period, rf_rate, strategy="Max Sharpe", risk_model="Sample Covariance", optimization_period=None, turnover_limit=None):
    """
    Simulates periodic rebalancing using ONLY past data (No Look-Ahead Bias).
    """
    n_assets = len(returns_df.columns)
    n_days = len(returns_df)
    
    # We need at least lookback + 1 days
    if n_days < lookback + 1:
        return None, None, "Not enough data for the specified lookback period."

    # Default optimization period if not provided
    if optimization_period is None:
        optimization_period = rebalance_period

    # Portfolio values
    portfolio_daily_returns = []
    dates = []
    
    # To recording
    weights_record = []
    rebalance_dates = []
    
    # Initial Setup
    current_day = lookback
    last_optimization_day = -99999 # Force optimization on first run
    
    # Store current target weights
    # Initially equal weight or whatever strategy yields first run
    current_target_weights = np.array([1/n_assets] * n_assets)
    
    # NEED TO TRACK ACTUAL WEIGHTS BEFORE REBALANCING FOR TURNOVER CONSTRAINT
    # On first run, we have no "previous weights" to constrain against (start from cash).
    # So we don't pass current_weights on first optimization.
    
    # Turnover Tracking
    turnover_list = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Drifted weights from previous period (initially None)
    drifted_weights_incoming = None

    while current_day < n_days:
        # Determine if we need to optimize (T1) or just rebalance (T2)
        days_since_opt = current_day - last_optimization_day
        
        needs_optimization = (days_since_opt >= optimization_period) or (last_optimization_day < 0)
        
        if needs_optimization:
            # 1. Training Window (Past Data)
            train_returns = returns_df.iloc[current_day - lookback : current_day]
            
            # 2. RUN OPTIMIZATION -> New Target Weights
            # Pass drifted_weights_incoming as current_weights if not None
            # If drifted_weights_incoming is None, it means first run -> No Constraint.
            
            new_weights = optimize_portfolio(
                train_returns, 
                strategy, 
                rf_rate, 
                risk_model,
                current_weights=drifted_weights_incoming,
                turnover_limit=turnover_limit
            )
            
            # Update State
            current_target_weights = new_weights
            last_optimization_day = current_day
            
            action_label = "Optimized"
        else:
            # MAINTENANCE: Keep existing target weights
            # No new optimization. We just re-assert current_target_weights
            action_label = "Rebalanced"
            
        # Calculate Turnover (if not first run)
        if drifted_weights_incoming is not None:
             t_val = np.sum(np.abs(current_target_weights - drifted_weights_incoming))
             turnover_list.append(t_val)
        else:
             # First rebalance (Cash -> Assets), usually ignored or 100%
             turnover_list.append(0.0) 

        # Record Applied Weights
        weights_record.append(current_target_weights)
        rebalance_dates.append(returns_df.index[current_day])
        
        # 3. Apply weights to "Test" Window (Next Period = T2)
        next_rebalance = min(current_day + rebalance_period, n_days)
        test_returns_slice = returns_df.iloc[current_day : next_rebalance]
        
        if test_returns_slice.empty:
            break
            
        # Calc Period Returns
        # Note: This simple dot product assumes continuous rebalancing or short period approx.
        # For strict daily simulation, we should drift weights daily.
        # For 'rebalance_period' step, we assume Buy-and-Hold for that period.
        
        # Exact Buy-and-Hold simulation for the slice:
        # LOG RETURNS UPDATE: exp(cumsum)
        period_cum_ret = np.exp(test_returns_slice.cumsum())
        
        # End of period drift (for turnover calc next step)
        drifted_weights_end = current_target_weights * period_cum_ret.iloc[-1]
        drifted_weights_end /= drifted_weights_end.sum()
        
        # Calculate Turnover NOW for THIS rebalance action
        # Handled at start of loop using drifted_weights_incoming
        pass
 

        # Calculate Portfolio Return for this period (Buy-and-Hold)
        # Port_Value_t = Sum(W_i * Asset_Value_t)
        # Re-normalized weights not needed for return calc if we use base 1.
        
        # Weighted sum of cumulative returns? No.
        # Port_Cum_Day_t = Sum(W_target_i * (1 + R_asset_i_cum))
        # LOG RETURNS FIX:
        period_port_cum = np.exp(test_returns_slice.cumsum()).dot(current_target_weights)
        period_port_ret = period_port_cum.pct_change().fillna(0) # First day is 0 change from 1.0
        # Fix first day return: (Val_1 - 1.0) / 1.0
        period_port_ret.iloc[0] = period_port_cum.iloc[0] - 1.0
        
        portfolio_daily_returns.extend(period_port_ret.tolist())
        dates.extend(test_returns_slice.index.tolist())
        
        # Prepare for next loop
        # The weights at the END of this slice are the incoming drifted weights for next
        # LOG RETURNS FIX: prod(1+r) -> exp(sum(r))
        drifted_weights_incoming = current_target_weights * np.exp(test_returns_slice.sum())
        drifted_weights_incoming /= drifted_weights_incoming.sum() # Normalize
        
        current_day = next_rebalance
        
        # Progress
        prog = min(current_day / n_days, 1.0)
        progress_bar.progress(prog)
    
    status_text.empty()
    progress_bar.empty()
    
    backtest_res_df = pd.DataFrame({'Portfolio': portfolio_daily_returns}, index=dates)
    weights_df = pd.DataFrame(weights_record, index=rebalance_dates, columns=returns_df.columns)
    
    # Pack additional stats
    stats = {
        'turnover': np.mean(turnover_list) * (252 / rebalance_period) if turnover_list else 0.0
    }
    
    return backtest_res_df, weights_df, None, stats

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
        
        # Extended fetch for ML backtesting accuracy
        bt_buffer = 4 if enable_dvanced_mode else 2
        bt_start_needed = pd.to_datetime(bt_start_date) - timedelta(days=int(lookback_period) * bt_buffer)
        
        fetch_start = min(analysis_start, bt_start_needed)
        fetch_end = max(pd.to_datetime(ref_date), pd.to_datetime(bt_end_date))

        with st.spinner("Fetching Asset Data..."):
            df_fetched = fetch_price_data(all_assets, fetch_start, fetch_end, mismatch_action)
        
        if df_fetched.empty:
            st.error("No data fetched. Please check your asset selection.")
        else:
            df_prices = df_fetched.dropna(axis=1, how='all').dropna()
            
            # --- Advanced Mode & ADF Filter ---
            adf_results = None
            excluded_assets = []
            
            if enable_dvanced_mode:
                # ADF Tests (Standard Diagnostics)
                with st.spinner("Running Statistical Diagnostics (ADF)..."):
                    # Run on Analysis Window Data
                    if len(df_prices) > lookback_period:
                        df_analysis_raw = df_prices.iloc[-int(lookback_period):]
                    else:
                        df_analysis_raw = df_prices
                    
                    adf_results = {}
                    for col in df_analysis_raw.columns:
                        try:
                            # Return ADF (Stationarity of returns is key for most models)
                            p_val = statistics_engine.perform_adf_test(statistics_engine.get_log_returns(df_analysis_raw[col]))
                            adf_results[col] = p_val
                        except:
                            adf_results[col] = 1.0 # Fail safe
                    
                    # Apply Filter if enabled
                    if filter_stationary:
                        stationary_assets = [ticker for ticker, p in adf_results.items() if p < 0.05]
                        excluded_assets = [ticker for ticker in df_prices.columns if ticker not in stationary_assets]
                        
                        if excluded_assets:
                            st.warning(f"⚠️ Excluded {len(excluded_assets)} non-stationary assets: {', '.join(excluded_assets)}")
                            df_prices = df_prices[stationary_assets]
            
            if df_prices.empty or len(df_prices.columns) < 2:
                st.error("Not enough assets remaining after filtering (need at least 2). Please uncheck filter or add more assets.")
            else:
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
                    daily_returns_analysis = statistics_engine.get_log_returns(df_analysis)
                    corr = daily_returns_analysis.corr()
                    fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r')
                    st.plotly_chart(fig_corr)

                # TAB 2: Efficient Frontier
                with tabs[1]:
                    st.subheader("Efficient Frontier Simulation (60-Day Horizon)")
                    daily_returns_analysis = statistics_engine.get_log_returns(df_analysis)
                    
                    # Horizon 60 days
                    mean_returns = daily_returns_analysis.mean() * 60
                    # Covariance: T-Dist * 60/252 scaling
                    cov_matrix = statistics_engine.estimate_multivariate_t_cov(daily_returns_analysis)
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
                    
                    # Locate Max Sharpe & Min Vol
                    max_sharpe_idx = results_frame['Sharpe'].idxmax()
                    min_vol_idx = results_frame['Volatility'].idxmin()
                    
                    max_sharpe_port = results_frame.iloc[max_sharpe_idx]
                    min_vol_port = results_frame.iloc[min_vol_idx]
                    
                    # Plotly Scatter
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=results_frame['Volatility'], y=results_frame['Return'],
                        mode='markers',
                        marker=dict(
                            size=5, 
                            color=results_frame['Sharpe'], 
                            colorscale='Viridis', 
                            showscale=True,
                            colorbar=dict(title="Sharpe Ratio")
                        ),
                        text=[f"Sharpe: {s:.2f}" for s in results_frame['Sharpe']],
                        name='Portfolios'
                    ))
                    
                    # Add Markers
                    fig.add_trace(go.Scatter(
                        x=[max_sharpe_port['Volatility']], y=[max_sharpe_port['Return']],
                        mode='markers', 
                        marker=dict(color='red', size=15, symbol='star'),
                        name='Max Sharpe'
                    ))
                    fig.add_trace(go.Scatter(
                        x=[min_vol_port['Volatility']], y=[min_vol_port['Return']],
                        mode='markers', 
                        marker=dict(color='blue', size=15, symbol='diamond'),
                        name='Min Volatility'
                    ))
                    
                    fig.update_layout(
                        title="Efficient Frontier Simulation (60-Day Projection)",
                        xaxis_title="60-Day Volatility", 
                        yaxis_title="60-Day Expected Return",
                        width=800, height=500
                    )
                    st.plotly_chart(fig)

                # TAB 3: Optimization
                with tabs[2]:
                    st.subheader("Portfolio Optimization")
                    
                    if selected_strategy:
                        # Clean strategy label for optimization call if needed
                        strat_key = "Maximum Diversification" if "Maximum Diversification" in selected_strategy or "MDP" in selected_strategy else selected_strategy
                        
                        opt_weights = optimize_portfolio(
                            statistics_engine.get_log_returns(df_analysis), 
                            strat_key, 
                            risk_free_rate, 
                            risk_model
                        )
                        
                        st.write(f"**Selected Strategy:** {selected_strategy}")
                        
                        # Filter for display (Zero-Weight Filtering)
                        w_df = pd.DataFrame({'Asset': df_analysis.columns, 'Weight': opt_weights})
                        w_df_display = w_df[w_df['Weight'] >= 0.0001].sort_values(by='Weight', ascending=False)
                        
                        col1, col2 = st.columns([1, 2])
                        with col1:
                            st.dataframe(w_df_display.style.format({'Weight': '{:.2%}'}), hide_index=True)
                        with col2:
                            fig_pie = px.pie(w_df_display, values='Weight', names='Asset', title="Target Allocation")
                            st.plotly_chart(fig_pie, use_container_width=True)

                        # --- 5단계: 매수 주식 수량 계산기 (Integer Share Allocation with Tolerance Mode) ---
                        if enable_integer_allocation:
                            st.markdown("---")
                            st.subheader("🛒 5단계: 매수 주식 수량 계산기 (Integer Share Allocation)")
                            st.caption(f"투자금액: **{total_investment_krw:,.0f} 원** | 오차 모드: **{tolerance_mode}** | 출처: **{allocation_source}**")
                            
                            # Get latest close price for each asset
                            latest_prices = df_analysis.iloc[-1].to_dict()

                            if allocation_source == "사용자 직접 자산 선택 및 비중 지정" and custom_asset_weights:
                                target_weights_map = custom_asset_weights
                            else:
                                target_weights_map = dict(zip(df_analysis.columns, opt_weights))
                            
                            alloc_res = allocate_integer_shares(target_weights_map, latest_prices, total_investment_krw, tolerance_mode)
                            
                            if alloc_res:
                                col_m1, col_m2, col_m3 = st.columns(3)
                                col_m1.metric("총 매수 소진 금액", f"{alloc_res['total_spent']:,.0f} 원")
                                col_m2.metric("잔여 현금", f"{alloc_res['remaining_cash']:,.0f} 원")
                                col_m3.metric("투자 오차율", f"{alloc_res['error_rate'] * 100:+.2f}%")
                                
                                if alloc_res.get('skipped_expensive'):
                                    exp_names = ", ".join([f"{item[0]} ({item[1]:,.0f}원)" for item in alloc_res['skipped_expensive']])
                                    st.info(f"💡 1주 가격이 설정하신 총 투자금({total_investment_krw:,.0f}원)을 초과하는 고가주는 매수 대상에서 자동 제외 처리되었습니다: **{exp_names}**")

                                st.dataframe(alloc_res['df'], use_container_width=True, hide_index=True)
                            else:
                                st.warning("유효한 매수 대상 자산이 없거나 가격 데이터가 부족합니다.")

                # TAB 4: Backtest
                with tabs[3]:
                    st.subheader("Backtest Performance")
                    
                    # Backtest Data Slicing
                    # Use bt_start_date and bt_end_date
                    bt_slice_start = pd.to_datetime(bt_start_date)
                    
                    df_bt = df_prices.loc[(df_prices.index <= pd.to_datetime(bt_end_date)) & (df_prices.index >= bt_slice_start)]
                    df_bt = df_prices.loc[(df_prices.index <= pd.to_datetime(bt_end_date)) & (df_prices.index >= bt_slice_start)]
                    # Use Log Returns for Backtest
                    
                    req_start = pd.to_datetime(bt_start_date) - timedelta(days=int(lookback_period) + 60)
                    
                    daily_returns_bt_strict = statistics_engine.get_log_returns(df_prices.loc[(df_prices.index >= req_start) & (df_prices.index <= pd.to_datetime(bt_end_date))])

                    if len(daily_returns_bt_strict) < lookback_period + 1:
                        st.warning("Not enough data for backtest lookback.")
                    else:
                        with st.spinner("Running Backtest..."):
                            bt_res, bt_weights, err, bt_stats = backtest_portfolio(
                                daily_returns_bt_strict, 
                                int(lookback_period), 
                                int(maintenance_period), # Use T2 for stepping
                                risk_free_rate, 
                                selected_strategy, 
                                risk_model,
                                int(optimization_period), # T1
                                turnover_limit if enable_turnover_constraint else None
                            )
                        
                        if err: st.error(err)
                        elif bt_res is not None:
                            # Truncate and Display (Copying allow-truncation logic from v1)
                            bt_res = bt_res.loc[bt_res.index >= pd.to_datetime(bt_start_date)]
                            if not bt_res.empty:
                                bt_cum = (1 + bt_res).cumprod()
                                bt_cum.columns = ['Strategy']
                                
                                # Benchmark (Equal Weight)
                                # LOG RETURNS FIX: Convert to Simple Returns for correct Portfolio Sum
                                sliced_rets = daily_returns_bt_strict.loc[bt_res.index]
                                simple_rets_bm = np.exp(sliced_rets) - 1
                                eq_weights = np.array([1/len(sliced_rets.columns)] * len(sliced_rets.columns))
                                bm_ret = simple_rets_bm.dot(eq_weights)
                                bm_cum = (1 + bm_ret).cumprod()
                                
                                # S&P 500 Benchmark (SPY)
                                spy_cum = None
                                try:
                                    # Try FinanceDataReader first (reliable)
                                    import FinanceDataReader as fdr
                                    spy_raw = fdr.DataReader('SPY', bt_start_date, bt_end_date)
                                    
                                    if not spy_raw.empty:
                                        # FDR usually returns 'Close' or 'Adj Close' as columns if single ticker? 
                                        # Actually returns DataFrame with columns: Open, High, Low, Close, Adj Close, Volume
                                        spy_col = spy_raw['Adj Close'] if 'Adj Close' in spy_raw else spy_raw['Close']
                                        
                                        # Align SPY to Backtest Dates
                                        spy_aligned = spy_col.reindex(bt_res.index).fillna(method='ffill').fillna(0)
                                        spy_ret = spy_aligned.pct_change().fillna(0)
                                        spy_cum = (1 + spy_ret).cumprod()
                                    else:
                                        # Fallback to yfinance if FDR empty (unlikely)
                                        spy_raw = yf.download("SPY", start=bt_start_date, end=bt_end_date, progress=False)
                                        if not spy_raw.empty:
                                            if isinstance(spy_raw.columns, pd.MultiIndex):
                                                spy_col = spy_raw['Adj Close'] if 'Adj Close' in spy_raw else spy_raw['Close']
                                            else:
                                                spy_col = spy_raw['Adj Close'] if 'Adj Close' in spy_raw else spy_raw['Close']
                                                
                                            spy_aligned = spy_col.reindex(bt_res.index).fillna(method='ffill').fillna(0)
                                            spy_ret = spy_aligned.pct_change().fillna(0)
                                            spy_cum = (1 + spy_ret).cumprod()
                                except Exception as e:
                                    st.warning(f"Benchmark (SPY) fetch failed: {e}")

                                # Combine for Chart
                                combined = pd.concat([bt_cum, bm_cum], axis=1)
                                combined.columns = ['Strategy', 'Equal Weight']
                                
                                if spy_cum is not None:
                                    combined['S&P 500 (SPY)'] = spy_cum

                                # --- Performance Metrics ---
                                def calc_metrics(series):
                                    if series.empty: return {}
                                    total_ret = (series.iloc[-1] - series.iloc[0]) / series.iloc[0]
                                    days = (series.index[-1] - series.index[0]).days
                                    cagr = (series.iloc[-1] / series.iloc[0]) ** (365/days) - 1 if days > 0 else 0
                                    
                                    # Daily returns for vol/sharpe
                                    # Daily returns for vol/sharpe
                                    # Convert to log returns for consistency if input is price series (not here, series is cumulative return)
                                    # Series is NAV (1.0 -> ...).
                                    # Metrics usually use simple returns for CAGR/Sharpe convention, but let's be consistent.
                                    # CAGR is independent of return type.
                                    # Sharpe: usually arithmetic. 
                                    # Let's keep metrics standard for comparable output, BUT use log returns for Volality calculation?
                                    # User only asked to change "Current Arithmetic Return -> Log Return" and "Optimization Logic".
                                    # Reporting metrics (CAGR, Sharpe) usually follows standard definitions.
                                    # Let's stick to simple pct_change for final Reporting Metrics to avoid confusion, 
                                    # OR use log returns:
                                    daily_ret = np.log(series / series.shift(1)).dropna()
                                    if daily_ret.empty: return {}
                                    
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
                                        'Sharpe Ratio': sharpe,
                                        'Avg Turnover': 0.0 # Placeholder
                                    }

                                # Metrics
                                try:
                                    met_strat = calc_metrics(bt_cum['Strategy'])
                                    met_bm = calc_metrics(bm_cum) 
                                    
                                    # Inject Turnover to Strategy Metrics
                                    if bt_stats and 'turnover' in bt_stats:
                                        met_strat['Avg Turnover'] = bt_stats['turnover']
                                    
                                    metrics_list = [met_strat, met_bm]
                                    index_list = ['Strategy', 'Equal Weight']
                                    
                                    if spy_cum is not None:
                                        met_spy = calc_metrics(spy_cum)
                                        metrics_list.append(met_spy)
                                        index_list.append('S&P 500 (SPY)')
                                    
                                    df_metrics = pd.DataFrame(metrics_list, index=index_list)
                                    st.subheader("Performance Summary")
                                    st.dataframe(df_metrics.style.format("{:.2%}"), use_container_width=True)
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
                            
                            st.write("Result of Augmented Dickey-Fuller Test on Asset Returns (Null Hypothesis: Non-Stationary)")
                            st.caption("Green: Stationary (p < 0.05), Red: Non-Stationary (p >= 0.05). Stationary series are generally more predictable/stable in mean.")
                            
                            st.dataframe(df_adf.style.map(lambda v: 'color: red;' if v > 0.05 else 'color: green;', subset=['ADF p-value']), use_container_width=True)
                            
                            fig_adf = px.bar(df_adf, x=df_adf.index, y='ADF p-value', color='Stationary', title="Stationarity of Asset Returns")
                            fig_adf.add_hline(y=0.05, line_dash="dash", line_color="red")
                            st.plotly_chart(fig_adf)
                        else:
                            st.info("No ADF results available. Try adjusting the date range or assets.")

else:
    st.info("👈 Please configure your portfolio in the sidebar and click **Run Analysis**.")
