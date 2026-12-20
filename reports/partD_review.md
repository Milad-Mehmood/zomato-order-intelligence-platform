# Second opinion on the original retrieval results

This offline diagnostic leaves the measured support responses and user ratings unchanged. It tests whether a second retrieval method could help a human spot an incorrect source. It does not evaluate generated answer quality.

For each question and indexed policy, extract content words, document codes and shared concepts such as preparation or cancellation. Sum the inverse document frequencies of the distinct shared features. Withhold the suggestion on a tie or zero score. Ask a human to check disagreements and weak matches, including single signals without a matching document code. This table describes the baseline. The revised assistant separately checks whether the suggestion has enough evidence to promote it within the shortlist.

| Question ID | Recorded source | Lexical suggestion | Expected | Routing | Reason |
| --- | --- | --- | --- | --- | --- |
| 1 | ZPOL-RP-09 | ZPOL-RF-01 | ZPOL-RF-01 | review | Source unconfirmed |
| 2 | ZPOL-RF-02 | — | ZPOL-RF-02 | review | No unique lexical match |
| 3 | ZPOL-RF-02 | ZPOL-RF-03 | ZPOL-RF-03 | review | Source unconfirmed |
| 4 | ZPOL-DL-01 | ZPOL-DL-01 | ZPOL-DL-01 | retain | Lexical agreement |
| 5 | ZPOL-PY-02 | ZPOL-DL-02 | ZPOL-DL-02 | review | Source unconfirmed |
| 6 | ZPOL-PY-01 | ZPOL-PY-01 | ZPOL-PY-01 | review | Only one shared signal |
| 7 | ZPOL-PY-02 | — | ZPOL-PY-02 | review | No unique lexical match |
| 8 | ZPOL-AC-01 | ZPOL-AC-01 | ZPOL-AC-01 | review | Only one shared signal |
| 9 | ZPOL-AC-02 | ZPOL-AC-02 | ZPOL-AC-02 | retain | Lexical agreement |
| 10 | ZPOL-QL-01 | ZPOL-QL-01 | ZPOL-QL-01 | review | Only one shared signal |
| 11 | ZPOL-QL-02 | — | ZPOL-QL-02 | review | No unique lexical match |
| 12 | ZPOL-PR-01 | ZPOL-PR-01 | ZPOL-PR-01 | retain | Lexical agreement |
| 13 | ZPOL-GC-04 | ZPOL-GC-04 | ZPOL-GC-04 | retain | Lexical agreement |
| 14 | ZPOL-RP-07 | ZPOL-RP-07 | ZPOL-RP-07 | retain | Lexical agreement |
| 15 | ZPOL-RP-09 | ZPOL-RP-09 | ZPOL-RP-09 | retain | Lexical agreement |
| 16 | ZPOL-PR-02 | ZPOL-PR-02 | ZPOL-PR-02 | retain | Lexical agreement |

The second opinion flagged 3 of 3 incorrect sources and suggested the expected policy in 3 of those 3 cases. It also escalated 6 of 13 correct sources. Total review load was 9/16.

## Outside questions

Individual outside responses were not saved in the baseline judgement file. The following is a standalone check of whether the fallback proposes any candidate, without assuming how the original system answered each question.

| Outside question | Candidate |
| --- | --- |
| Can I schedule tomorrow's lunch in advance? | — |
| Can I tip my rider with a gift card? | — |
| Do you have a student discount on dinner? | — |
| Do you deliver birthday cakes in Edinburgh? | — |
| Which planet has the most moons? | — |
| How do I tune a violin? | — |
| Who won the last chess championship? | — |
| What is the tallest mountain in Europe? | — |

The lexical method withheld a candidate for 8/8 outside questions. Any remaining suggestions are spurious because overlapping words alone cannot establish that a policy covers a request. Keep the existing refusal for rejected queries and never use a lexical suggestion to override it.

The vocabulary was informed by observed errors. These are exploratory results on the original benchmark. Before deployment, measure missed errors and staff workload on fresh paraphrases and unsupported requests, including requests sharing product names with valid policies.
