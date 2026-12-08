import pytest
from src.black_scholes import bs_call, bs_put, call_delta, gamma, vega
from src.binomial import binomial_call
from src.volatility import ewma_volatility

def test_hull_example_call():
    # Hull's example from Book 4: stock 42, strike 40, rate 10%, vol 20%, 6 months
    price = bs_call(S=42, K=40, r=0.10, sigma=0.20, T=0.5)
    assert price == pytest.approx(4.76, abs=0.01)

def test_hull_example_put():
    # Same Hull example: the put should come out near 0.81
    price = bs_put(S=42, K=40, r=0.10, sigma=0.20, T=0.5)
    assert price == pytest.approx(0.81, abs=0.01)

def test_call_delta():
    d = call_delta(S=42, K=40, r=0.10, sigma=0.20, T=0.5)
    assert d == pytest.approx(0.7791, abs=0.001)

def test_gamma():
    g = gamma(S=42, K=40, r=0.10, sigma=0.20, T=0.5)
    assert g == pytest.approx(0.0500, abs=0.001)

def test_vega():
    v = vega(S=42, K=40, r=0.10, sigma=0.20, T=0.5)
    assert v == pytest.approx(8.81, abs=0.01)


def test_binomial_matches_black_scholes():
    tree = binomial_call(S=42, K=40, r=0.10, sigma=0.20, T=0.5, N=500)
    assert tree == pytest.approx(4.76, abs=0.02)


def test_ewma_volatility():
    vol = ewma_volatility([0.01, -0.02, 0.015], lam=0.94)
    assert vol == pytest.approx(0.011154, abs=1e-5)

def test_rejects_negative_volatility():
    with pytest.raises(ValueError):
        bs_call(S=100, K=100, r=0.05, sigma=-0.2, T=1)

def test_rejects_percent_typed_as_number():
    with pytest.raises(ValueError):
        bs_call(S=100, K=100, r=5, sigma=0.2, T=1)  # 5 instead of 0.05