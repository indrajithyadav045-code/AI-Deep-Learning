import io
import json

import pytest

import rag


@pytest.fixture(scope="module")
def index():
    return rag.Index()


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)


def test_answer_cites_the_right_file(index):
    answer, hits = rag.ask(index, "When will I get my money back?")
    assert "7 business days" in answer and answer.endswith("[1]")
    assert hits[0][1].source == "returns.md:5"


def test_unrelated_question_is_refused(index):
    assert rag.ask(index, "What is the capital of France?")[0] == rag.NOT_FOUND


def test_long_paragraph_is_split_with_overlap(tmp_path):
    path = tmp_path / "long.txt"
    path.write_text(" ".join(str(i) for i in range(150)))
    chunks = rag.chunk_file(path)
    assert [len(c.text.split()) for c in chunks] == [80, 80, 30]
    assert chunks[1].text.split()[0] == "60"


@pytest.mark.parametrize("reply, expected", [
    ("Within 7 days [1].", "Within 7 days [1]."),
    ("NOT_FOUND", rag.NOT_FOUND),
    ("An answer with no citation", rag.NOT_FOUND),
    ("Cites a passage that does not exist [9]", rag.NOT_FOUND),
])
def test_model_reply_must_cite(index, monkeypatch, reply, expected):
    body = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
    monkeypatch.setattr(rag.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(body))
    assert rag.llm_answer("q", index.search("refund"), "fake") == expected
