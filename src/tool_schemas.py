def make_tool(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }

OPTION_PARAMS = {
    "S": {"type": "number", "description": "Current stock price"},
    "K": {"type": "number", "description": "Strike price"},
    "r": {"type": "number", "description": "Risk-free rate as a decimal, e.g. 0.05 for 5%"},
    "sigma": {"type": "number", "description": "Volatility as a decimal, e.g. 0.20 for 20%"},
    "T": {"type": "number", "description": "Time to expiry in years, e.g. 0.5 for six months"},
}
OPTION_REQUIRED = ["S", "K", "r", "sigma", "T"]

TOOL_SCHEMAS = [
    make_tool("bs_call", "Price a European call option using Black-Scholes.",
              OPTION_PARAMS, OPTION_REQUIRED),
    make_tool("bs_put", "Price a European put option using Black-Scholes.",
              OPTION_PARAMS, OPTION_REQUIRED),
    make_tool("call_delta", "Calculate the delta of a European call option.",
              OPTION_PARAMS, OPTION_REQUIRED),
    make_tool("gamma", "Calculate the gamma of a European option.",
              OPTION_PARAMS, OPTION_REQUIRED),
    make_tool("vega", "Calculate the vega of a European option.",
              OPTION_PARAMS, OPTION_REQUIRED),
    make_tool("binomial_call", "Price a European call option using the binomial model.",
              {**OPTION_PARAMS, "N": {"type": "integer", "description": "Number of steps in the binomial tree"}},
              [*OPTION_REQUIRED, "N"]),
    make_tool("ewma_volatility", "Calculate the exponentially weighted moving average volatility.",
              {"returns": {"type": "array", "items": {"type": "number"}}, "lam": {"type": "number"}},
              ["returns", "lam"])
]