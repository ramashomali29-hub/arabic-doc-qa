"""Measure answer quality on a fixed question set.

    python evals/run_evals.py                  # the agent
    python evals/run_evals.py --pipeline rag   # the simple RAG pipeline, to compare
    python evals/run_evals.py --delay 10       # wait between questions (free-tier rate limits)

An answer is correct if it is grounded and contains every expected number (in digits or words)
or an accepted phrase, or, for out-of-scope questions, if it is refused.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from textutil import number_words, numbers_in  # noqa: E402


def grade(case, result):
    """Return True/False for: correct, right tool (None if not relevant)."""
    if case.get("refuse"):
        return not result["grounded"], None
    expected = numbers_in(" ".join(map(str, case.get("numbers", []))))
    has_numbers = bool(expected) and expected <= numbers_in(result["answer"]) | number_words(result["answer"])
    has_text = any(t in result["answer"] for t in case.get("accept_text", []))
    correct = result["grounded"] and (has_numbers or has_text)
    if "steps" not in result:
        return correct, None
    return correct, any(s["tool"] in case["tools"] for s in result["steps"])


def percent(values):
    values = [v for v in values if v is not None]
    return round(100 * sum(values) / len(values), 1) if values else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pipeline", choices=["agent", "rag"], default="agent")
    p.add_argument("--delay", type=float, default=0, help="seconds between questions")
    p.add_argument("--min-correct", type=float, default=0, help="exit with an error below this percentage")
    args = p.parse_args()

    os.chdir(ROOT)  # the databases use relative paths
    from llm import llm_settings
    provider, model, _ = llm_settings()
    if args.pipeline == "agent":
        from agent import ask_agent as ask
    else:
        from rag import ask

    with open(os.path.join(ROOT, "evals", "questions.json"), encoding="utf-8") as f:
        cases = json.load(f)
    rows = []
    for i, case in enumerate(cases):
        if i and args.delay:
            time.sleep(args.delay)
        start = time.time()
        try:
            result, error = ask(case["question"]), None
            correct, right_tool = grade(case, result)
        except Exception as e:  # quota or network: report it, do not count it as a wrong answer
            result, error, correct, right_tool = {}, type(e).__name__, None, None
        rows.append({"id": case["id"], "type": case["type"], "correct": correct, "right_tool": right_tool,
                     "seconds": round(time.time() - start, 1), "error": error, **result})
        print(f"{'ERROR' if error else 'ok' if correct else 'WRONG':6}{case['id']}  {error or ''}")

    errors = sum(1 for r in rows if r["error"])
    summary = {"pipeline": args.pipeline, "model": f"{provider}/{model}",
               "vector_db": os.getenv("VECTOR_DB", "chroma"), "questions": len(rows), "errors": errors,
               "correct_percent": percent([r["correct"] for r in rows]),
               "right_tool_percent": percent([r["right_tool"] for r in rows]),
               "by_type": {t: percent([r["correct"] for r in rows if r["type"] == t])
                           for t in dict.fromkeys(r["type"] for r in rows)}}
    print(json.dumps(summary, indent=2))
    os.makedirs("evals/results", exist_ok=True)
    out = f"evals/results/{args.pipeline}_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("Saved", out)
    if errors or (summary["correct_percent"] or 0) < args.min_correct:
        sys.exit(1)


if __name__ == "__main__":
    main()
