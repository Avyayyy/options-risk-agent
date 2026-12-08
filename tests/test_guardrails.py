from src.guardrails import ungrounded_numbers

CALLS = [{"name": "bs_call",
          "args": {"S": 42, "K": 40, "r": 0.10, "sigma": 0.20, "T": 0.5},
          "result": 4.7594}]

def test_grounded_answer_passes():
    answer = "The call is worth 4.76 with a 10% rate and a 40 strike."
    assert ungrounded_numbers(answer, CALLS) == []

def test_invented_number_is_caught():
    answer = "The call is worth 4.76, and there is a 63 percent chance of profit."
    assert ungrounded_numbers(answer, CALLS) == [63.0]

def test_numbered_list_markers_ignored():
    answer = "I can't advise on that. I can help with:\n1. Pricing\n2. Greeks\n3. Volatility"
    assert ungrounded_numbers(answer, []) == []

def test_numbers_the_user_typed_are_allowed():
    user = "Price a call with spot 100, strike 105, rate 5%, vol 20%"
    answer = "You gave spot 100, strike 105, rate 5% and vol 20%. How many years to expiry?"
    assert ungrounded_numbers(answer, [], user) == []