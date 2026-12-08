from src.black_scholes import bs_call, bs_put, call_delta, gamma, vega
from src.binomial import binomial_call
from src.volatility import ewma_volatility

TOOLS = {
    "bs_call": bs_call,
    "bs_put": bs_put,
    "call_delta": call_delta,
    "gamma": gamma,
    "vega": vega,
    "binomial_call": binomial_call,
    "ewma_volatility": ewma_volatility,
}