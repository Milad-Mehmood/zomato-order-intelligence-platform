"""Paired comparison on a frozen set. Labels are used only after serving."""
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from app import support


def read(path):
    return json.loads(Path(path).read_text())


def paired(question):
    current = support.answer(question)
    guard = current["guardrails"]
    assert "models" not in guard and "index" not in guard
    # The only changed step is shortlist selection. Identical paths can share
    # the same deterministic generation. Replay every promotion without it.
    if guard.get("promoted"):
        with patch.object(support, "select_source", lambda q, ranked: ranked[0]):
            original = support.answer(question)
        assert original["guardrails"]["neural_top"] == guard["neural_top"]
    else:
        original = current
    return original, current


def outcome(response):
    if response["refused"]:
        return "refused"
    if not response["sources"]:
        return "no source"
    source, = response["sources"]
    assert response["answer"] == support.POLICIES[source]
    return source


def main():
    cases = read("data/support_challenge.json")
    known = {r["question"] for r in read("data/golden_set.json")} | set(read("data/oos_questions.json"))
    prompts = {row["question"] for row in cases}
    assert len(prompts) == len(cases) == 44 and not prompts & known
    counts = Counter(item["expected_doc_id"] for item in cases)
    assert counts == {**dict.fromkeys(support.POLICIES, 2), None: 8}
    holdout = read("data/support_holdout.json")
    assert len(holdout) == len({r["question"] for r in holdout}) == 12
    assert all(x["question"] not in known | prompts for x in holdout)
    assert sorted(Counter(x["expected_doc_id"] for x in holdout).values()) == [3] * 4
    rows = []
    for case in cases + holdout:
        q = case["question"]
        before, after = map(outcome, paired(q))
        rows.append([q, case["expected_doc_id"] or "refused", before, after])
        print(len(rows), before, after, flush=True)
    supported = [r for r in rows[:len(cases)] if r[1] != "refused"]
    outside = [r for r in rows if r[1] == "refused"]
    fresh = rows[len(cases):]
    lines = ["# Fresh policy questions", "",
             "A separate AI agent prepared two new requests per policy and eight unsupported requests. "
             "An early rule counted a word and its synonym group as two signals. That changed a correct "
             "pre-acceptance refund answer into a preparation-stage answer. The revised rule requires "
             "two distinct shared concepts or a matching policy code. These first 44 cases therefore "
             "count as development data. The last 12 paraphrases were kept separate until the revised "
             "rule was fixed. They cover missing items, both cancellation stages and an unreachable rider. These synthetic examples "
             "probe wording changes and cannot establish performance on real tickets.", "",
             "The original path uses the first cross-encoder result. The revised path can promote a "
             "corroborated match within its shortlist. Both use the same input guard, cosine cutoff, "
             "generator and quote check. Identical paths reuse the same response. Every promotion "
             "also runs with promotion disabled. A correct answer must quote the expected policy. "
             "The unsupported cases require refusal.", "",
             "| Measure | Original | Revised |", "| --- | --- | --- |"]
    for name, group in [("Correct policy", supported), ("Unsupported refused", outside), ("Fresh holdout", fresh)]:
        values = [sum(r[1] == r[i] for r in group) for i in (2, 3)]
        lines.append(f"| {name} | {values[0]}/{len(group)} | {values[1]}/{len(group)} |")
    wins = sum(a != target == b for _, target, a, b in rows)
    losses = sum(a == target != b for _, target, a, b in rows)
    lines.extend(["", f"Cases corrected = {wins}. Previously correct cases lost = {losses}. "
                  "A confident wrong quotation can mislead a customer. Check the specific failures "
                  "below before relying on this approach for live decisions.", "",
                  "| Request | Expected | Original | Revised |", "| --- | --- | --- | --- |"])
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    Path("reports/partD_challenge.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:11]))


if __name__ == "__main__":
    main()
