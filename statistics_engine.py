import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from pypfopt import black_litterman, risk_models

def perform_adf_test(series):
    """
    Performs Augmented Dickey-Fuller test on a time series.
    Returns the p-value.
    """
    try:
        # constant, trend, or constant+trend?
        # Usually returns have 0 mean, so maybe 'nc' (no constant)? 
        # But let's stick to default 'c' (constant only) as robust default.
        result = adfuller(series.dropna(), autolag='AIC')
        return result[1] # p-value
    except:
        return 1.0 # Fail safe: assume non-stationary (high p-value)

def map_p_value_to_omega(p_value, variance):
    """
    Maps ADF p-value to Black-Litterman Uncertainty (Omega).
    High p-value (Non-stationary) -> High Uncertainty (Low Confidence).
    Low p-value (Stationary) -> Low Uncertainty (High Confidence).
    
    Heuristic: Omega = P_value * Variance * Scale_Factor
    """
    # Simple linear mapping for MVP
    # If p < 0.05 (Stationary), Omega is small (confident).
    # If p > 0.05 (Non-stationary), Omega is large.
    
    scale_factor = 10.0 if p_value > 0.05 else 1.0
    return variance * p_value * scale_factor

def get_black_litterman_weights(prices, market_caps=None, risk_free_rate=0.035, viewing_method='ML', prediction_dict=None):
    """
    Wraps pypfopt's Black-Litterman model.
    viewing_method: 'ML' (uses provided prediction_dict as views) or None.
    prediction_dict: {ticker: expected_return, ...}
    """
    # 1. Market Implied Returns (Prior)
    # We need market caps for truly accurate BL, but can assume equal if missing or fetch.
    # For MVP, let's assume market equilibrium = historical mean (simplification) 
    # OR better: use pypfopt's market_implied_prior_returns if we have a benchmark.
    # Let's use simple historical covariance for risk.
    
    S = risk_models.CovarianceShrinkage(prices).ledoit_wolf()
    delta = black_litterman.market_implied_risk_aversion(prices)
    
    # Prior: Market Implied Returns
    # Note: Requires a benchmark. If not provided, pypfopt uses SPY usually or we provide prices.
    # If we don't have benchmark weights, we assume equal weight as "market".
    # This is rough. Alternatively, just use historical mean as Prior.
    # Let's use standard scalar delta * Sigma * w_mkt
    
    n_assets = len(prices.columns)
    market_weights = np.array([1/n_assets] * n_assets) # Equal weight assumption for MVP
    market_prior = delta * S.dot(market_weights)
    
    # 2. Views (Q) & Uncertainty (Omega)
    # Q: Vector of Views (Expected Returns)
    # P: Picking Matrix (Identity for absolute views)
    
    if viewing_method == 'ML' and prediction_dict:
        # Build Q and P
        view_dict = prediction_dict # {ticker: return}
        
        # Calculate Omega based on some heuristic or use 'idf' method
        # Here we can integrate the ADF based confidence if we passed it.
        # For now, let's use Idzorek's method (confidences) if we had them, 
        # or simple proportional to variance.
        
        # Using pypfopt's BlackLittermanModel
        # We need to compute absolute views
        
        # We'll instantiate BL with absolute views
        bl = black_litterman.BlackLittermanModel(S, pi=market_prior, absolute_views=view_dict)
        
        # Provide Omega? If not provided, it's calculated by pypfopt (He & Litterman)
        # Custom Omega mapping can be done here if we want to enforce ADF logic.
        # But pypfopt's default is often fine for start.
        
        ret_bl = bl.bl_returns()
        S_bl = bl.bl_cov()
        
        # Optimize using these new estimates
        from pypfopt.efficient_frontier import EfficientFrontier
        ef = EfficientFrontier(ret_bl, S_bl)
        weights = ef.max_sharpe(risk_free_rate=risk_free_rate)
        return weights
        
    else:
        return None # Fallback
