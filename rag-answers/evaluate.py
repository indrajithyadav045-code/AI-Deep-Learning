"""Run fixed questions and count how many behave correctly (quote mode, no API key)."""
import os

os.environ.pop("HF_TOKEN", None)
os.environ.pop("LLM_API_KEY", None)

from rag import NOT_FOUND, Index, ask

# (question, words the answer must contain, or None when the documents have no answer)
CASES = [
    ("How many days do I have to return an item?", "30 days"),
    ("When will I get my money back?", "7 business days"),
    ("Can I return opened software?", "cannot be returned"),
    ("My parcel arrived broken, what should I do?", "48 hours"),
    ("How long does standard delivery take?", "3 to 5"),
    ("Is delivery free?", "499"),
    ("Do you ship outside India?", "only within India"),
    ("How do I reset my password?", "Forgot password"),
    ("Someone else logged into my account", "change your password"),
    ("When is support open?", "Monday to Saturday"),
    ("What is the capital of France?", None),
    ("Who is the CEO of the company?", None),
    ("Do you sell gift cards?", None),
    ("What is the warranty on laptops?", None),
    ("Can I pay with cryptocurrency?", None),
    ("How do I cook rice?", None),
]

if __name__ == "__main__":
    index, passed = Index(), 0
    for question, expected in CASES:
        answer, hits = ask(index, question)
        ok = answer == NOT_FOUND if expected is None else expected.lower() in answer.lower()
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {hits[0][0]:.2f}  {question}  ->  {answer}")
    print(f"\n{passed}/{len(CASES)} passed")
