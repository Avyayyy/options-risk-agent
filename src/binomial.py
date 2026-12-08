import math
from src.black_scholes import check_option_inputs

def binomial_call(S, K, r, sigma, T, N=500):
    check_option_inputs(S, K, r, sigma, T)
    dt = T / N
    u = math.exp(sigma * math.sqrt(dt)) 
    d = 1 / u
    p = (math.exp(r * dt) - d) / (u - d)

    # option payoffs at maturity, for j = 0..N up-moves
    values = [max(S * u**j * d**(N - j) - K, 0) for j in range(N + 1)]

    # walk backwards through the tree, one step at a time
    for step in range(N - 1, -1, -1):
        values = [math.exp(-r * dt) * (p * values[j + 1] + (1 - p) * values[j]) for j in range(step + 1)]

    return values[0]