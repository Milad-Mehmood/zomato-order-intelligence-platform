# Ticket routing on new wording

These synthetic examples were written after seeing the benchmark result. The intended labels were set before inference. This small diagnostic checks how the frozen prompts handle unfamiliar wording. It does not count towards the 100-ticket score.

- Zero-shot accuracy was 11/12.
- Few-shot accuracy was 10/12.

| category        | text                                                                                         | zero            | few             |
|:----------------|:---------------------------------------------------------------------------------------------|:----------------|:----------------|
| delivery_delay  | The tracking screen has said two minutes away since half time and the match is over.         | delivery_delay  | delivery_delay  |
| delivery_delay  | I placed lunch at noon and it is nearly tea time. Where is it?                               | delivery_delay  | delivery_delay  |
| refund          | You approved the credit last Monday. When will it reach my bank?                             | payment_failure | payment_failure |
| refund          | I paid for the whole thing and cancelled immediately. How can I recover what I paid?         | refund          | payment_failure |
| wrong_item      | The receipt says veggie wrap but the box contains chicken.                                   | wrong_item      | wrong_item      |
| wrong_item      | There were meant to be two soups. The bag only had one.                                      | wrong_item      | wrong_item      |
| payment_failure | The app said to try again but my bank shows two charges for one meal.                        | payment_failure | payment_failure |
| payment_failure | My card works everywhere else. Here the checkout keeps bouncing me back to the payment page. | payment_failure | payment_failure |
| food_quality    | The lid was sealed but the milk in the dessert had turned sour.                              | food_quality    | food_quality    |
| food_quality    | The centre of the chicken was still pink and raw.                                            | food_quality    | food_quality    |
| account         | My verification code keeps going to a phone number I no longer own.                          | account         | account         |
| account         | I moved last week. How can I remove my old flat from my saved places?                        | account         | account         |
