import math
from scipy.stats import norm

def bs_call(S, K, r, sigma, T):
    check_option_inputs(S, K, r, sigma, T)
    d1 = _d1(S, K, r, sigma, T)
    d2 = d1 - sigma * math.sqrt(T)
    return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)

def bs_put(S, K, r, sigma, T):
    check_option_inputs(S, K, r, sigma, T)
    call = bs_call(S, K, r, sigma, T)
    return call - S + K * math.exp(-r * T)

def _d1(S, K, r, sigma, T):
    return (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))

def call_delta(S, K, r, sigma, T):
    check_option_inputs(S, K, r, sigma, T)
    return norm.cdf(_d1(S, K, r, sigma, T))

def gamma(S, K, r, sigma, T):
    check_option_inputs(S, K, r, sigma, T)
    d1 = _d1(S, K, r, sigma, T)
    return norm.pdf(d1) / (S * sigma * math.sqrt(T))

def vega(S, K, r, sigma, T):
    check_option_inputs(S, K, r, sigma, T)
    d1 = _d1(S, K, r, sigma, T)
    return S * norm.pdf(d1) * math.sqrt(T)

def check_option_inputs(S, K, r, sigma, T):
    if S <= 0 or K <= 0:
        raise ValueError("Stock price and strike must be positive.")
    if sigma <= 0 or sigma > 5:
        raise ValueError("Volatility must be a positive decimal, e.g. 0.20 for 20%.")
    if T <= 0:
        raise ValueError("Time to expiry must be positive, in years.")
    if r < -0.5 or r > 1:
        raise ValueError("The rate should be a decimal, e.g. 0.05 for 5%.")