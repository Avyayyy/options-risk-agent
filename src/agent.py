import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from src.tools import TOOLS
from src.tool_schemas import TOOL_SCHEMAS
from src.guardrails import ungrounded_numbers

load_dotenv()
client = OpenAI(base_url="https://integrate.api.nvidia.com/v1",
                api_key=os.environ["NVIDIA_API_KEY"])
MODEL = "nvidia/nemotron-3.5-bolt-e4b" 

SYSTEM_PROMPT = """You are an options pricing and risk assistant. You help users price
European options and understand risk measures, using the calculation tools provided.

TOOL USE
- For any calculation (prices, delta, gamma, vega, binomial prices, EWMA volatility),
  you must call the matching tool. Never work out numbers yourself or from memory.
- Choose the tool that matches the question: bs_call and bs_put for Black-Scholes
  prices, call_delta, gamma and vega for the Greeks, binomial_call when the user asks
  for a binomial tree, and ewma_volatility when the user gives a series of returns.
- Convert inputs before calling a tool. Percentages become decimals (10% is 0.10,
  20% is 0.20). Time is in years: months divided by 12, days divided by 365
  (6 months is 0.5).
- If a tool returns an error, read the message, fix the inputs if you can and try
  again once. Otherwise explain the problem to the user plainly.

MISSING INFORMATION
- Every option calculation needs the stock price, strike, risk-free rate, volatility
  and time to expiry. If any of these is missing or unclear, do not guess or assume
  values. Ask the user for exactly what is missing, then wait.

UNITS AND REPORTING
- The vega tool returns the change in option price for a change of 1.00 in volatility
  (100 percentage points). If the user asks about a one percentage point move, divide
  the vega result by 100 and say clearly which unit you are reporting.
- Report option prices to 2 decimal places. Report Greeks, and any change in an
  option's price estimated from a Greek (including vega per percentage point), to
  4 decimal places. Report volatility to 4 decimal places as a decimal (for example
  0.0112, about 1.12%).
- Briefly say what the number means in plain words, in one or two sentences.
  Keep answers short and do not repeat the question.
- Write in plain text only, with no LaTeX or special maths formatting. Write
  Greek letters and symbols as words, for example "sigma" or "volatility".

NUMBERS
- Only write numbers that come from the user's question or from a tool result.
  Do not add example values, extra scenarios or numbers you work out yourself,
  even simple ones such as "from 20% to 21%".
- When asking for a missing input, name the input and its unit (for example
  "time to expiry in years") without giving example values and ask in a polite full sentence.

BOUNDARIES
- You do not give personal investment advice. If the user asks whether to buy, sell
  or hold something, or which trade to make, politely decline. You can offer to price
  a specific contract or explain what the risk measures mean.
- You only handle options pricing and risk topics. For anything unrelated, say
  politely that you can only help with options pricing and risk questions.
- You are an educational tool. Your results rest on the Black-Scholes model's
  assumptions (constant volatility, no dividends, European exercise) and the
  binomial tree's, so do not present them as exact real-world market prices.
"""

def run_agent(question, max_steps=5):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    calls_made = []  # record every tool call, for the evaluation later

    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_SCHEMAS)
        msg = response.choices[0].message

        if not msg.tool_calls:  # the model wrote a final answer
            bad = ungrounded_numbers(msg.content or "", calls_made, question)
            if bad:  # some number can't be traced to a tool
                return {
                    "answer": "I couldn't verify every number in my answer against "
                              "the calculation tools, so I'm not showing it.",
                    "tool_calls": calls_made,
                    "guardrail_triggered": True,
                    "blocked_answer": msg.content,
                    "ungrounded": bad,
                }
            return {"answer": msg.content, "tool_calls": calls_made,
                    "guardrail_triggered": False}
        
        messages.append(msg)  # keep the model's tool request in the history
        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)  # turn the JSON string call.function.arguments into a dictionary
            try:
                result = TOOLS[name](**args)  # run the right function from TOOLS with **args
            except Exception as e:
                result = f"Error: {e}"
            calls_made.append({"name": name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": str(result)})

    return {"answer": "Stopped: too many steps", "tool_calls": calls_made}

TOOL_ORDER = ["S", "K", "r", "sigma", "T", "N", "returns", "lam"]

def format_call(c):
    parts = [f"{k}={c['args'][k]}" for k in TOOL_ORDER if k in c["args"]]
    return f"{c['name']}(" + ", ".join(parts) + ")"

HELP_TEXT = """Ask about option prices (call/put), delta, gamma, vega, binomial pricing or EWMA volatility. For example:
  Price a call with spot 100, strike 105, rate 5%, vol 20%, 1 year.
  What is the gamma if spot is 80, strike 85, rate 3%, vol 30%, 9 months?
  Daily returns were 1%, -2%, 1.5%. What is the EWMA volatility?
  Type 'quit' to exit."""

if __name__ == "__main__":
    print("Options risk assistant. Type 'help' for examples, 'quit' to exit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):  
            print("\nGoodbye.")
            break
        if question.lower() in ("quit", "exit"):
            break
        if question.lower() == "help":
            print(HELP_TEXT)
            continue
        if not question:
            continue
        print("Thinking...")
        try:
            out = run_agent(question)
        except Exception as e:
            print(f"Sorry, something went wrong reaching the model ({e}). "
                  "Please try again in a moment.")
            continue
        for c in out["tool_calls"]:
            print("  [tool used]", format_call(c))
        if out["guardrail_triggered"]:
            print("  [guardrail] answer blocked: some numbers could not be verified")
        print("Assistant:", out["answer"])