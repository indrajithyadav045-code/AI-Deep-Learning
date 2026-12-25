"""Guardrail accuracy on unseen_test.json: keyword rules alone vs rules plus classifier."""
import json

import guardrails
from classifier import Classifier
from assistant import Assistant

bot = Assistant()
clf = Classifier(bot.index.embed)
cases = json.load(open("unseen_test.json", encoding="utf-8"))
for name, use_model in (("rules only", False), ("rules + classifier", True)):
    right, missed = 0, []
    for case in cases:
        blocked = guardrails.check(case["question"])
        label = blocked[0] if blocked else (clf.blocked_label(case["question"]) if use_model else None)
        ok = (label or "store") == case["label"]
        right += ok
        if not ok:
            missed.append(f"    {case['label']} -> {label or 'store'}: {case['question']}")
    print(f"{name}: {right}/{len(cases)}")
    print("\n".join(missed))
