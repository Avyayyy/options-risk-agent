import json
from src.tools import TOOLS

with open("eval/test_questions.json") as f:
    questions = json.load(f)

for q in questions:
    if q["expected_tool"] is None:
        continue  # no number to check for these questions

    func = TOOLS[q["expected_tool"]]
    result = func(**q["expected_args"])

    if q["expected_tool"] == "vega":
        result = result / 100  

    ok = abs(result - q["expected_answer"]) <= q["tolerance"]
    print(q["id"], "PASS" if ok else "FAIL", round(result, 4), q["expected_answer"])