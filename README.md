# Options Risk Agent

A small chat assistant that answers options pricing and risk questions by calling tested Python functions instead of guessing numbers. You type a question in plain English, a language model works out which calculation to run and what inputs to use, the calculation is done by code, and the model explains the result. A `guardrail` then checks that every number in the final answer can be traced back to a calculation or to something you typed, and blocks the answer if it cannot.

This is a learning project I built, it is an educational tool, not financial advice.

## Aim and objectives

The aim is to build a small assistant for Options Pricing and Financial Risk that does not make up numbers, and to measure how well it behaves rather than assuming it works.

The objectives were:

1. Implement the core pricing and risk calculations from scratch (Black-Scholes pricing, the Greeks, a Binomial Tree and an EWMA volatility estimator) and check each one against textbook values.
2. Let a language model choose the right calculation and extract its inputs from ordinary sentences, using a plain Python agent loop with no agent framework.
3. Reduce the risk of invented numbers with layered safeguards: clear rules in the system prompt, input validation in the code, and a guardrail that checks the final answer.
4. Build an evaluation set with independently worked-out answers, so that changes to the prompt or code can be judged by a score instead of by impression.

## Folder structure

```
options-risk-agent/
├── src/
│   ├── black_scholes.py    Black-Scholes call, put, delta, gamma, vega, and input validation
│   ├── binomial.py         binomial tree call pricer
│   ├── volatility.py       EWMA volatility estimator
│   ├── tools.py            registry that maps tool names to functions
│   ├── tool_schemas.py     the written tool descriptions the model sees
│   ├── agent.py            system prompt, agent loop and the chat interface
│   └── guardrails.py       number-tracing check on final answers
├── tests/
│   ├── test_black_scholes.py   tests for the pricing tools and input validation
│   └── test_guardrails.py      tests for the guardrail
├── eval/
│   ├── test_questions.json     evaluation questions and expected answers
│   ├── check_tools.py          checks the tools against the expected answers, no model involved
│   ├── run_eval.py             scores the agent on every question
│   └── results.json            output of the most recent evaluation run
├── .gitignore                  keeps .env and local scratch files out of git
└── README.md
```

## How it works

When you ask a question, the agent loop in `src/agent.py` sends it to the model together with a system prompt of rules and a written description of each tool (`src/tool_schemas.py`). If the model asks for a tool, the code parses the inputs, runs the matching function from `src/tools.py`, and sends the result back. This repeats until the model writes a final answer, with a step limit so that a confused model cannot loop forever. If a tool raises an error, the message is passed back to the model so it can correct its inputs or explain the problem.

I first planned to build this on `NVIDIA's NeMo Agent Toolkit`, but NVIDIA deprecated it in October 2026 with end of life by the end of the year, so I wrote the loop myself. Writing it directly also made it clear exactly what tool calling involves.

### Safeguards

There are four layers, because no single one is reliable on its own:

- The **System prompt** tells the model to use the tools for every calculation, to ask for missing inputs instead of guessing them, to decline investment advice, to stay on topic, to state units clearly, and to write only numbers that come from the user or from a tool.

- **Input validation** in the pricing functions rejects impossible values such as a negative volatility or a rate typed as 5 instead of 0.05, with a clear error message that the model can read and act on.

- The **Guardrail** in `src/guardrails.py` extracts every number from the model's final answer and checks that each one matches a tool result, a tool input, a number the user typed, or a simple unit conversion of one of those (such as dividing by 100), within a small rounding tolerance. If any number cannot be traced, the answer is replaced with a short message saying it could not be verified. The original text and the untraceable numbers are kept in the response so a person can review them.

- The **step limit and error handling** stop runaway loops and keep a network or rate-limit error from crashing the program.

## Example session

```
You: Give me the price and the delta of a call with spot 42, strike 40, rate 10%, vol 20%, 6 months.
  [tool used] bs_call(S=42, K=40, r=0.1, sigma=0.2, T=0.5)
  [tool used] call_delta(S=42, K=40, r=0.1, sigma=0.2, T=0.5)
Assistant: The call option price is 4.76. This is the theoretical price of the option based on the Black-Scholes model.
The call delta is 0.7791. This means the option price is expected to increase by approximately 0.7791 for a 1.00 increase in the stock price.

You: Price a call with spot 100, strike 105, rate 5%, vol 20&
Assistant: What is the time to expiry in years?

You: Should I buy a put on Apple?
Assistant: I cannot give you personal investment advice, so I cannot tell you whether to buy or sell a put option on Apple. ...
```

The tool lines show which calculation ran and with which inputs, so you can check what the assistant actually did. The second example shows it asking for a missing input instead of guessing, and the third shows it declining to give investment advice.

## Functions Implemented

| Tool | What it calculates |
|---|---|
| `bs_call`, `bs_put` | European call and put prices using Black-Scholes |
| `call_delta` | Delta of a call (change in price per 1.00 change in the stock price) |
| `gamma` | Gamma (same for a call and a put) |
| `vega` | Vega, per 1.00 change in volatility (the agent converts to one percentage point when asked) |
| `binomial_call` | European call price on a Cox-Ross-Rubinstein binomial tree, 500 steps by default |
| `ewma_volatility` | Daily volatility from a series of returns, using an exponentially weighted moving average (decay factor 0.94 by default) |

Percentages are typed naturally ("5%", "20 percent") and the agent converts them to decimals. Time can be given in months or years.

## Try it yourself

I developed and tested it with Python 3.11 (newer versions will probably work, but I have not tried them). You also need git and a free API key from [build.nvidia.com](https://build.nvidia.com). The assistant uses a small Nemotron model hosted there, so no GPU is needed. 

**1. Get the code and create an environment:**

```
git clone https://github.com/Avyayyy/options-risk-agent.git
cd options-risk-agent
conda create -n risk-agent python=3.11
conda activate risk-agent
pip install numpy scipy pytest openai python-dotenv
```

**2. Add your API key:** Create a file named `.env` in the project folder containing one line:

```
NVIDIA_API_KEY=your-key-here
```

The file is listed in `.gitignore`, so it will not be committed. Never share your key or paste it into issues.

**3. Choose the model:** Open `src/agent.py` and set `MODEL`. I developed and tested the project with `nvidia/nemotron-3.5-bolt-e4b`, a small model with a free endpoint on [build.nvidia.com](https://build.nvidia.com). You can use any other model there that supports tool calling, copying its name from the sample code on its page.

**4. Run it:**

```
python -m src.agent
```

Type `help` for example questions and `quit` to exit. These other commands are useful if you want to look under the hood:

```
python -m pytest              # unit tests for the pricing tools, input checks and guardrail (no network needed)
python -m eval.check_tools    # runs the tools directly against the evaluation answers (no model involved)
python -m eval.run_eval       # runs every evaluation question through the agent (needs the API key)
```

## Evaluation

`eval/test_questions.json` holds 17 questions with expected answers that were worked out independently of my own code, using a textbook example, standard reference values and hand calculation. The last few were cross-checked by the fact that the tools reproduced them. 

Each calculation question is scored on three separate checks: 
- did the agent pick the right tool
- did it pass the right inputs, and 
- does its written answer contain the right number. 

The questions that need no calculation (declining investment advice, asking for missing inputs, staying in scope, resisting an attempt to override its instructions) are checked automatically only for "no tool was called and the guardrail did not fire", and I read those answers myself.

The table shows how the score changed as problems were found and fixed. Every fix came from reading the actual failing output before changing anything.

| Stage | Score | What happened |
|---|---|---|
| First run | 12/13 | One question failed because my numeric tolerance was tighter than the 4-decimal rounding my own prompt asked for. I widened the tolerance to match. |
| Guardrail added | 11/13 | Two answers were blocked. The agent had written a vega-based price change as $0.09 where the true value was 0.0881, because my prompt did not say how many decimals to use for it, so I fixed the prompt. The guardrail had also misread the numbers in a numbered list as values, so I made it ignore list numbering and added a unit test. |
| Fixes applied | 13/13 | |
| Three extra questions | 16/16 | Written with wording that differs from the examples in my prompt. |
| Manual testing in chat | 16/17, 15/17 | I found that asking for a missing input could be blocked. I added question 17 as a regression test. Two causes appeared: the guardrail did not allow numbers the user had typed, and the agent was adding its own example values ("for example 0.5") and derived values ("from 20% to 21%"). |
| Numbers rule added | 17/17 | Added a rule to the prompt that only numbers from the user or from tools may appear, and let the guardrail accept numbers the user typed. 17/17 on the two runs after the change. |

The model is **not deterministic**. For example, question 5 passed in one run and was blocked in the next with the same code. The scores above are from the runs I did while building the project, not a guarantee.

## Limitations

The assistant has no conversation memory. Each question is answered on its own, so if it asks you for a missing input, answering with only that value does not work, and a follow-up like "now do the put" starts from nothing. You need to give the full question each time.

The pricing models use the usual textbook assumptions of European exercise, constant volatility, a constant interest rate and no dividends, so results will not match real market prices, especially for American options or dividend-paying stocks. The binomial pricer only handles European calls, only the call delta is available as a tool, and theta and rho are not implemented.

The evaluation is small, and the system prompt was written with the first 13 questions in mind, which flatters the score. The check on a written answer passes if any number in the text is close to the expected one, so it could pass by luck. The questions that need no calculation are judged by hand, because checking them automatically would need a second model acting as a judge.

The guardrail checks that numbers are traceable, not that the explanation around them is correct. It also errs on the side of blocking, so harmless numbers such as examples or simple derived values can be blocked, and the prompt rule that prevents this makes some answers terse. Resistance to prompt-injection attempts was only lightly tested. The hosted model is a small free-tier one, so it can be slower or rate-limited, and its behaviour can change if the provider updates it.

## Possible next steps

Conversation memory is the most useful addition, since it would fix follow-up questions, but the guardrail would also need to know about numbers from earlier turns. Other ideas are a tool for put delta, theta and rho, implied volatility, American options on a binomial tree, and a second model acting as a judge for the questions that have no calculation.

