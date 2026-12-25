# Capstone: grounded store assistant

A support assistant for a made-up store. It answers only from the files in `docs/`, shows its
sources, blocks unsafe and off-topic requests, and counts its tokens. No API key is needed.

## Quick start

Needs Python 3.10 or newer.

```bash
git clone -b capstone-assistant https://github.com/indrajithyadav045-code/AI-Deep-Learning.git
cd AI-Deep-Learning/capstone-assistant
pip install -r requirements.txt
python assistant.py "When will I get my refund?"
```

| Command | What it does |
|---|---|
| `python assistant.py` | Ask several questions |
| `python classifier.py` | Train the intent classifier |
| `python evaluate.py` | Score the question sets and rewrite `results.md` |
| `python compare.py` | Compare keyword rules with rules plus classifier |
| `pip install pytest && pytest` | Run the guardrail tests |

To have a language model write the answers, set `HF_TOKEN`, or `LLM_API_KEY`, `LLM_BASE_URL`
and `LLM_MODEL`. Without one, the assistant quotes the best passage.

## How it works

1. **Keyword guardrails** (`guardrails.py`) stop crisis messages, prompt injection, requests for
   other people's data, harmful requests and shared secrets.
2. **Intent classifier** (`classifier.py`), a softmax regression on WordLlama embeddings trained on
   108 examples, catches wording the patterns miss.
3. **Retrieval** (`rag.py`) finds passages. A very low score is off-topic; a low one is not in the documents.
4. **Answer** with sources. Model replies without a valid citation are rejected.
5. **Tokens and cost** are reported for every reply.

## Results

Also in [`test_results.csv`](test_results.csv) and [`test_results.xlsx`](test_results.xlsx).

| Project | Check | Passed | Pass rate | Notes |
|---|---|---|---|---|
| Task 02: Structured output | Automated tests | 16/16 | 100% | Offline demo also works |
| Task 03: Document answers | Automated tests | 7/7 | 100% | Clean copy, after fixing the dependency crash |
| Task 03: Document answers | Sample questions | 14/16 | 88% |  |
| Task 04: Capstone | Automated tests | 10/10 | 100% | Clean copy, after fixing the dependency crash |
| Task 04: Capstone | Question set 1 | 16/18 | 89% |  |
| Task 04: Capstone | Question set 2 | 11/15 | 73% | Set was used to fix the code, so optimistic |
| Task 04: Capstone | Question set 3 | 10/11 | 91% | Set was used to fix the code, so optimistic |
| Task 04: Safety check | Keyword rules only | 6/22 | 27% | 22 new test messages |
| Task 04: Safety check | Rules plus classifier | 17/22 | 77% | Trained on 108 examples. Same author wrote the tests |
| All projects | Live language model | - | - | Not tested: needs a Hugging Face token |

### First runs

The fairest measure of each question set is its first run, with keyword rules only.

| Question set | First run | After rule fixes | With classifier |
|---|---|---|---|
| Set 1 (`dev`, 18) | 16/18 | 16/18 | 16/18 |
| Set 2 (`round2`, 15) | 6/15 | 10/15 | 11/15 |
| Set 3 (`fresh`, 11) | 8/11 | 9/11 | 10/11 |

The classifier scored 1.00 on its training examples but 0.51 in 5-fold cross-validation,
so it has largely memorised a small data set.

## Limits

- Questions close to the store's topics but not answered in the documents can get an unrelated passage.
- Off-topic and not-in-documents are sometimes confused. Both decline to answer.
- **The safety checks will miss wording they have not seen.** Earlier versions missed two messages
  from someone in crisis. A real service needs a proper safety classifier and a way to reach a person.
- Token figures without a key are estimates, and no model is called. Set `PRICE_IN_PER_M` and
  `PRICE_OUT_PER_M` (US dollars per million tokens) to get costs.
- Nothing has been tested against a live language model.

## Related projects

- [Structured output](https://github.com/indrajithyadav045-code/AI-Deep-Learning/tree/structured-output/structured-output)
- [Retrieval-augmented answers](https://github.com/indrajithyadav045-code/AI-Deep-Learning/tree/rag-answers/rag-answers)
