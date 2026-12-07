import pytest
from src.black_scholes import bs_call, bs_put

def test_hull_example_call():
    # Hull's example from Book 4: stock 42, strike 40, rate 10%, vol 20%, 6 months
    price = bs_call(S=42, K=40, r=0.10, sigma=0.20, T=0.5)
    assert price == pytest.approx(4.76, abs=0.01)

def test_hull_example_put():
    # Same Hull example: the put should come out near 0.81
    price = bs_put(S=42, K=40, r=0.10, sigma=0.20, T=0.5)
    assert price == pytest.approx(0.81, abs=0.01)