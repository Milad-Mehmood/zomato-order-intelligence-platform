"""A separate diagnostic written after the benchmark. Never used for selection."""
from pathlib import Path

import pandas as pd

from app.triage import LABELS, classify_ticket

cases = pd.read_csv("data/routing_challenge.csv")
assert set(cases.category) == set(LABELS)
assert cases.text.is_unique and set(cases.text).isdisjoint(pd.read_csv("data/tickets.csv").text)
lines = ["# Ticket routing on new wording", "",
         "These synthetic examples were written after seeing the benchmark result. "
         "The intended labels were set before inference. This small diagnostic checks how the frozen "
         "prompts handle unfamiliar wording. It does not count towards the 100-ticket score.", ""]
for variant in ("zero", "few"):
    prompt = Path(f"prompts/triage_{variant}_shot.txt").read_text()
    cases[variant] = [label or "invalid" for i in range(0, len(cases), 6)
                      for label in classify_ticket(cases.text.iloc[i:i+6].tolist(), prompt)]
    correct = (cases[variant] == cases.category).sum()
    lines.append(f"- {variant.title()}-shot accuracy was {correct}/{len(cases)}.")
    print(lines[-1], flush=True)
lines.extend(["", cases.to_markdown(index=False)])
Path("reports/partD_routing_challenge.md").write_text("\n".join(lines) + "\n")
