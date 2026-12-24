# Structured output: support ticket triage

Turns a customer message into JSON that code can rely on.

## What it does

| Requirement | Where in `triage.py` |
|---|---|
| Schema the output must match | `Ticket` (Pydantic, strict, no extra keys) |
| Validation that rejects bad output | type checks plus two business rules |
| Retry or repair path | `parse()` repairs, `triage()` retries, then falls back |

1. A valid reply is accepted as it is (`source="model"`).
2. Code fences or chatter around the JSON are stripped (`source="repaired"`).
3. Anything still invalid goes back to the model with the error, up to 3 attempts.
4. If all attempts fail, a safe ticket with `needs_human: true` is returned (`source="fallback"`).

## Run it

Needs Python 3.10 or newer.

```bash
cd structured-output
pip install -r requirements.txt
python triage.py --demo      # offline, scripted replies, no key needed
pytest                       # offline tests
```

With a real model (a Hugging Face token with Inference Providers permission):

```bash
export HF_TOKEN=your_token
python triage.py "I was charged twice for order #5120"
```

To use another OpenAI-compatible service, set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`.

## Decisions

- **Repair only removes wrapping.** It never guesses or changes values, so a wrong value is retried.
- **Valid does not mean correct.** The schema guarantees shape and types, not the right category.
- **Fallback instead of crashing.** Callers always get a `Ticket` and can check `source`.
  Check the printed errors, because a wrong API key also ends in the fallback.
- **The tests use scripted replies,** so they check this code and not a model's accuracy.
