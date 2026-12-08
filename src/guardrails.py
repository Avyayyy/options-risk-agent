import re

def numbers_in(text):
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)  # drop list numbering like "2. "
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", text.replace(",", ""))]

def is_close(n, a):
    return abs(n - a) <= 0.0001 or (n != 0 and abs((n - a) / n) <= 0.005)

def ungrounded_numbers(answer, tool_calls, user_text=""):
    allowed = [0, 1, 100]  # harmless numbers like "1 year" or "100 percentage points"
    for x in numbers_in(user_text):
        allowed += [x, x / 100, x * 100]  # numbers the user typed, and their percent forms
    for c in tool_calls:
        for v in c["args"].values():
            values = v if isinstance(v, list) else [v]
            for x in values:
                if isinstance(x, (int, float)):
                    allowed += [x, x * 100]  # the input itself, and its percent form
        r = c["result"]
        if isinstance(r, (int, float)):
            allowed += [r, r / 100, r * 100]  # the result, and unit conversions
    return [n for n in numbers_in(answer)
            if not any(is_close(n, a) for a in allowed)]