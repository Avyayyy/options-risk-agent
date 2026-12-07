import math

def ewma_volatility(returns, lam=0.94):
    var = returns[0] ** 2  # starting estimate of the variance
    for r in returns[1:]:
        var = lam * var + (1 - lam) * r**2
    return math.sqrt(var)