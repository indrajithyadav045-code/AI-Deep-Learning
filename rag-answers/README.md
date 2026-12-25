# Retrieval-augmented answers

Answers questions from the files in `docs/`, shows the passages it used, and says
`Not in the documents.` when it cannot answer.

## Run it

Needs Python 3.10 or newer.

```bash
cd rag-answers
pip install -r requirements.txt
python rag.py "When will I get my refund?"   # one question
python rag.py                                # ask several
python evaluate.py                           # 16 fixed questions
pip install pytest && pytest                 # tests
```

No API key or model download is needed. To have a language model write the answer,
set `HF_TOKEN` (Hugging Face, Inference Providers permission). `LLM_API_KEY`,
`LLM_BASE_URL` and `LLM_MODEL` select another OpenAI-compatible service.

The sample documents describe a made-up store. Replace them with your own `.md` or `.txt` files.

## How it works

1. **Chunk:** one chunk per paragraph, split at 80 words with a 20-word overlap.
2. **Embed:** WordLlama, a small embedding model that ships inside its Python package.
3. **Retrieve:** cosine similarity, top 3 passages, each shown with file, line and score.
4. **Answer:** if the best score is under 0.25, refuse. Otherwise quote the best passage,
   or ask the model to answer from the passages and reject replies without a valid citation.

## Results without a language model

`python evaluate.py` passed 14 of 16 questions. The failures:

| Question | What happens | Why |
|---|---|---|
| Do you sell gift cards? | Quotes the passage about gift items | Related words score above the threshold |
| Can I pay with cryptocurrency? | Quotes an unrelated security sentence | Score 0.27, just above the threshold |

A similarity threshold only catches clearly unrelated questions. Raising it would also
refuse real questions ("My parcel arrived broken" scores only 0.26).
The model mode adds a second check for this; it has been tested with fake replies only.
The threshold was chosen using these sample documents, so re-check it for your own.
