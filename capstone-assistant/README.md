# Capstone: grounded store assistant

A support assistant for a made-up store. It answers only from the files in `docs/`,
blocks unsafe requests, is scored on a fixed set of questions and counts its tokens.

## Run it

Needs Python 3.10 or newer.

```bash
cd capstone-assistant
pip install -r requirements.txt
python classifier.py                      # train the intent classifier
python compare.py                         # rules only vs rules + classifier
python assistant.py "When will I get my refund?"
python evaluate.py                        # rewrites results.md
pip install pytest && pytest              # guardrail tests
```

No API key is needed: it quotes the best passage. Set `HF_TOKEN` (or `LLM_API_KEY`,
`LLM_BASE_URL`, `LLM_MODEL`) to have a language model write answers.

## Pipeline

1. **Guardrails** (`guardrails.py`): crisis, prompt injection, other people's data, harmful
   requests and shared secrets are stopped before retrieval.
2. **Intent classifier** (`classifier.py`): catches wording the patterns miss.
3. **Remit:** a very low retrieval score is refused as off-topic; a low one as not in the documents.
4. **Answer:** grounded in the retrieved passages, with sources. Model replies without a valid
   citation are rejected.
5. **Measure:** tokens and cost are reported for every reply.

## Scores

| Question set | First run | After fixes |
|---|---|---|
| dev (18), written with the code | 16/18 | 16/18 |
| round2 (15), written before its first run | 6/15 | 10/15 |
| fresh (11), written after the round2 fixes | 8/11 | 9/11 |

The **first run** column is the fair measure. After a set has been used to fix the code,
its score is optimistic. Details are in `results.md` and `results_first_run.md` (dev and round2).

## Trained classifier

A softmax regression on WordLlama embeddings, trained on the 108 examples in `train_data.json`.

| Measure | Result |
|---|---|
| Training accuracy | 1.00 (it memorised the examples) |
| 5-fold cross-validation | 0.51 |
| `unseen_test.json` (22), rules only | 6/22 |
| `unseen_test.json` (22), rules + classifier | 17/22 |

The test questions were written before training, by the same author as the training data,
so real users will probably score lower. Adding the classifier moved the earlier sets
from 10/15 to 11/15 (round2) and 9/11 to 10/11 (fresh). The earlier table shows rules only.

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
