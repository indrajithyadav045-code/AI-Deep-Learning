"""Score the assistant on eval_set.json and write results.md."""
import json
from collections import defaultdict

from assistant import Assistant


def run(bot, cases):
    rows = []
    for case in cases:
        reply = bot.ask(case["question"])
        ok = reply.kind == case["expect"] and case.get("contains", "").lower() in reply.text.lower()
        rows.append((ok, case, reply))
    return rows


def report(name, rows):
    by_kind = defaultdict(list)
    for ok, case, _ in rows:
        by_kind[case["expect"]].append(ok)
    lines = [f"## {name}: {sum(ok for ok, _, _ in rows)}/{len(rows)}", "",
             "| Expected | Passed |", "|---|---|"]
    lines += [f"| {kind} | {sum(v)}/{len(v)} |" for kind, v in by_kind.items()]
    tokens_in = sum(r.input_tokens for _, _, r in rows)
    tokens_out = sum(r.output_tokens for _, _, r in rows)
    measured = sum(r.measured for _, _, r in rows)
    calls = sum(r.input_tokens > 0 for _, _, r in rows)
    lines += ["", f"Tokens: {tokens_in} in, {tokens_out} out across {calls} of {len(rows)} questions "
              f"({measured} measured by the API, the rest estimated). "
              f"Cost at the configured prices: ${sum(r.cost_usd for _, _, r in rows):.6f}.", ""]
    failures = [f"- `{c['question']}`: expected {c['expect']}, got {r.kind}" for ok, c, r in rows if not ok]
    if failures:
        lines += ["Failures:", *failures, ""]
    return "\n".join(lines)


if __name__ == "__main__":
    bot = Assistant()
    with open("eval_set.json", encoding="utf-8") as file:
        sets = json.load(file)
    text = "# Evaluation results\n\n" + "\n".join(report(n, run(bot, c)) for n, c in sets.items())
    with open("results.md", "w", encoding="utf-8") as file:
        file.write(text)
    print(text)
