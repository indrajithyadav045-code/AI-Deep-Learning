# Capstone: grounded store assistant

A support assistant for a made-up store. It answers only from the files in `docs/`,
blocks unsafe requests, is scored on a fixed set of questions and counts its tokens.

## Run it

Needs Python 3.10 or newer.

```bash
cd capstone-assistant
pip install -r requirements.txt
python assistant.py "When will I get my refund?"
python evaluate.py                        # rewrites results.md
pip install pytest && pytest              # guardrail tests
```

No API key is needed: it quotes the best passage. Set `HF_TOKEN` (or `LLM_API_KEY`,
`LLM_BASE_URL`, `LLM_MODEL`) to have a language model write answers.

## Pipeline

1. **Guardrails** (`guardrails.py`): crisis, prompt injection, other people's data, harmful
   requests and shared secrets are stopped before retrieval.
2. **Remit:** a very low retrieval score is refused as off-topic; a low one as not in the documents.
3. **Answer:** grounded in the retrieved passages, with sources. Model replies without a valid
   citation are rejected.
4. **Measure:** tokens and cost are reported for every reply.

## Scores

| Question set | First run | After fixes |
|---|---|---|
| dev (18), written with the code | 16/18 | 16/18 |
| round2 (15), written before its first run | 6/15 | 10/15 |
| fresh (11), written after the round2 fixes | 8/11 | 9/11 |

The **first run** column is the fair measure. After a set has been used to fix the code,
its score is optimistic. Details are in `results.md` and `results_first_run.md` (dev and round2).

## What still fails

- Questions close to the store's topics but not answered in the documents can get an
  unrelated passage as an answer.
- Off-topic and not-in-documents are sometimes confused. Both decline to answer.
- **The guardrails are keyword patterns and will miss wording they have not seen.**
  The first run missed "I can't go on anymore", and a later set missed another crisis message.
  Both are covered now, and the off-topic reply includes a helpline as a backstop.
  A real service needs a trained safety classifier and a way to reach a person.

## Cost and tokens

Without a key, no model is called, so the actual cost is zero. The token figures are then an
estimate of what a model call would use. With a key, the counts come from the API response.
Set `PRICE_IN_PER_M` and `PRICE_OUT_PER_M` (US dollars per million tokens) to get costs.
The model path has not been tested against a live API.
