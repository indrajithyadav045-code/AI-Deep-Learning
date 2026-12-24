import json

import pytest

from triage import Ticket, parse, triage

GOOD = {"category": "delivery", "urgency": "medium", "summary": "Order is late.", "needs_human": False}


def scripted(*replies):
    queue = iter(replies)

    def model(_messages):
        reply = next(queue)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return model


def run(*replies):
    return triage("msg", model=scripted(*replies), delay=0)


@pytest.mark.parametrize("change", [
    {"urgency": "urgent"},                                # not in the list
    {"needs_human": "false"},                             # string, not a boolean
    {"summary": ""},                                      # empty
    {"extra": 1},                                         # unknown key
    {"category": "billing"},                              # breaks the human-review rule
    {"category": "account_security", "needs_human": True},  # urgency must be high
])
def test_rejects_bad_output(change):
    with pytest.raises(ValueError):
        parse(json.dumps(GOOD | change))


def test_rejects_missing_key():
    with pytest.raises(ValueError):
        parse(json.dumps({k: v for k, v in GOOD.items() if k != "summary"}))


def test_clean_reply():
    result = run(json.dumps(GOOD))
    assert (result.source, result.attempts) == ("model", 1)


def test_repairs_fence_and_chatter():
    result = run(f"Here {{you}} go:\n```json\n{json.dumps(GOOD)}\n```")
    assert (result.source, result.attempts) == ("repaired", 1)


def test_retry_after_bad_reply():
    result = run("not json", json.dumps(GOOD))
    assert result.attempts == 2 and result.source == "model"


def test_retry_after_network_error():
    result = run(TimeoutError("slow"), json.dumps(GOOD))
    assert result.attempts == 2 and result.source == "model"


@pytest.mark.parametrize("bad", ["", None, "[1, 2]", "{broken", OSError("down")])
def test_fallback_is_always_valid(bad):
    result = run(bad, bad, bad)
    assert result.source == "fallback"
    assert isinstance(result.ticket, Ticket) and result.ticket.needs_human
