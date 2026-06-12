"""A tiny evaluation harness for answer quality.

Define question / expected-substring pairs for your own documents, then run:

    python -m evals.eval_rag

It prints a pass rate so you can measure the impact of changes to chunk size,
top_k, the prompt, or the model. This is the kind of number you can put on a
resume bullet and defend in an interview.
"""
from app.rag import answer

# (question, substring that a correct answer should contain - case-insensitive)
GOLDEN = [
    ("What is the remote work policy?", "remote"),
    ("How many vacation days do full-time employees get?", "20"),
    ("What is required for expenses above $200?", "finance"),
]


def run():
    passed = 0
    for question, expected in GOLDEN:
        out = answer(question)
        ok = expected.lower() in out["answer"].lower()
        passed += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {question}")
        if not ok:
            print(f"    expected substring: {expected!r}")
            print(f"    got: {out['answer'][:160]}...")

    pct = round(100 * passed / len(GOLDEN))
    print(f"\nPass rate: {passed}/{len(GOLDEN)} ({pct}%)")


if __name__ == "__main__":
    run()
