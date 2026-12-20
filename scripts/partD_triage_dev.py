"""Compare instructions on unique development texts only."""
from pathlib import Path
from statistics import mean

import pandas as pd
from app.triage import constrained

tickets = pd.read_csv("data/tickets.csv")
held_out = set(tickets.sample(100, random_state=42).text)
examples = {line.split(" => ")[0] for path in Path("prompts").glob("triage*.txt")
            for line in path.read_text().splitlines() if " => " in line}
assert held_out.isdisjoint(examples)
dev = tickets[~tickets.text.isin(held_out | examples)].drop_duplicates("text")
assert set(dev.text).isdisjoint(held_out | examples)
lines = ["# Ticket routing development check", "",
         f"Exclude all {len(held_out)} distinct evaluation texts and {len(examples)} worked examples. "
         f"Keep one copy of each of the remaining {len(dev)} texts. Related ticket templates can still "
         "appear on both sides, so this comparison only tests wording changes within the synthetic data.",
         "", "| Model | Prompt | Correct | Accuracy | Invalid |", "| --- | --- | ---: | ---: | ---: |"]
scores = {}
for kind, size in [("chat", "0.5B"), ("routing", "1.5B")]:
    variants = ["zero_shot", "few_shot"]
    if kind == "chat":
        variants.extend(["revised_zero", "revised_few"])
    for name in variants:
        prompt = Path(f"prompts/triage_{name}.txt").read_text()
        guesses = []
        for i in range(0, len(dev), 10):
            guesses.extend(constrained(dev.text.iloc[i:i+10].tolist(), prompt, kind))
        matches = [a == b for a, b in zip(dev.category, guesses)]
        scores[size, name] = sum(matches)
        lines.append(f"| {size} | {name} | {sum(matches)} | {mean(matches):.1%} | {guesses.count(None)} |")
        print(lines[-1], flush=True)
lines.extend(["", "The longer descriptions helped the smaller model with examples but hurt it without "
              f"examples. The larger model routed {scores['1.5B', 'zero_shot']} of {len(dev)} development tickets correctly with the original "
              "zero-shot prompt. The earlier pilot selected the larger model for both prompts after directly comparing first-token logits (83/88 versus 42/88 without examples). The table uses the final Transformers generate method with a token constraint. The two implementations gave slightly different counts. The larger "
              "few-shot run was a follow-up check. The original prompts stayed fixed to isolate the model "
              "change under constrained decoding.", "",
              "Each category begins with a different token. The decoder restricts the first choice to these "
              "tokens and completes the only legal JSON continuation. A valid response can still be wrong."])
Path("reports/partD_triage_dev.md").write_text("\n".join(lines) + "\n")
