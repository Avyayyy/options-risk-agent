import math
from scipy.stats import norm

def bs_call(S, K, r, sigma, T):
    d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)

def bs_put(S, K, r, sigma, T):
    call = bs_call(S, K, r, sigma, T)
    return call - S + K * math.exp(-r * T)