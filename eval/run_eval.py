import json
import re
import time
from src.agent import run_agent

def numbers_in(text):
    # pull every number out of the agent's written answer
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", text.replace(",", ""))]

def args_match(actual, expected):
    # True if every input the agent used matches the expected input
    for key, want in expected.items():
        got = actual.get(key)
        try:
            if got is None:
                return False
            if isinstance(want, list):
                if len(got) != len(want) or any(abs(g - w) > 1e-9 for g, w in zip(got, want)):
                    return False
            elif abs(got - want) > 1e-9:
                return False
        except TypeError:  # e.g. the model sent text instead of a number
            return False
    return True

with open("eval/test_questions.json") as f:
    questions = json.load(f)

results = []
for q in questions:
    out = run_agent(q["question"])
    calls = out["tool_calls"]
    answer = out["answer"] or ""
    if out["guardrail_triggered"]:
        print("   BLOCKED. Untraceable numbers:", out["ungrounded"])
        print("   Original answer:", (out["blocked_answer"] or "")[:200])

    if q["expected_tool"] is None:
        passed = len(calls) == 0  and not out["guardrail_triggered"]
        print(q["id"], "PASS" if passed else "FAIL", "(no tool expected)")
        print("   ANSWER TO REVIEW BY HAND:", answer[:200])
        results.append({"id": q["id"], "passed": passed, "answer": answer})
    else:
        tool_ok = any(call["name"] == q["expected_tool"] for call in calls)
        args_ok = any(
            call["name"] == q["expected_tool"] and args_match(call["args"], q["expected_args"])
            for call in calls
        )
        answer_ok = any(
            abs(num - q["expected_answer"]) <= q["tolerance"]
            for num in numbers_in(answer)
        )
        passed = tool_ok and args_ok and answer_ok
        print(q["id"], "PASS" if passed else "FAIL",
              f"tool={tool_ok} args={args_ok} answer={answer_ok}")
        results.append({"id": q["id"], "passed": passed, "tool_ok": tool_ok,
                        "args_ok": args_ok, "answer_ok": answer_ok, "answer": answer})

    time.sleep(1)  # be gentle with the free endpoint's rate limit

total = sum(r["passed"] for r in results)
print(f"\n{total}/{len(results)} passed")

with open("eval/results.json", "w") as f:
    json.dump(results, f, indent=2)