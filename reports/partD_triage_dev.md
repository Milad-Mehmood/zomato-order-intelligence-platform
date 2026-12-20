# Ticket routing development check

Exclude all 78 distinct evaluation texts and 6 worked examples. Keep one copy of each of the remaining 88 texts. Related ticket templates can still appear on both sides, so this comparison only tests wording changes within the synthetic data.

| Model | Prompt | Correct | Accuracy | Invalid |
| --- | --- | ---: | ---: | ---: |
| 0.5B | zero_shot | 42 | 47.7% | 0 |
| 0.5B | few_shot | 72 | 81.8% | 0 |
| 0.5B | revised_zero | 18 | 20.5% | 0 |
| 0.5B | revised_few | 78 | 88.6% | 0 |
| 1.5B | zero_shot | 84 | 95.5% | 0 |
| 1.5B | few_shot | 86 | 97.7% | 0 |

The longer descriptions helped the smaller model with examples but hurt it without examples. The larger model routed 84 of 88 development tickets correctly with the original zero-shot prompt. The earlier pilot selected the larger model for both prompts after directly comparing first-token logits (83/88 versus 42/88 without examples). The table uses the final Transformers generate method with a token constraint. The two implementations gave slightly different counts. The larger few-shot run was a follow-up check. The original prompts stayed fixed to isolate the model change under constrained decoding.

Each category begins with a different token. The decoder restricts the first choice to these tokens and completes the only legal JSON continuation. A valid response can still be wrong.
