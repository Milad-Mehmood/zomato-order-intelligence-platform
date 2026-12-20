# Fresh policy questions

A separate AI agent prepared two new requests per policy and eight unsupported requests. An early rule counted a word and its synonym group as two signals. That changed a correct pre-acceptance refund answer into a preparation-stage answer. The revised rule requires two distinct shared concepts or a matching policy code. These first 44 cases therefore count as development data. The last 12 paraphrases were kept separate until the revised rule was fixed. They cover missing items, both cancellation stages and an unreachable rider. These synthetic examples probe wording changes and cannot establish performance on real tickets.

The original path uses the first cross-encoder result. The revised path can promote a corroborated match within its shortlist. Both use the same input guard, cosine cutoff, generator and quote check. Identical paths reuse the same response. Every promotion also runs with promotion disabled. A correct answer must quote the expected policy. The unsupported cases require refusal.

| Measure | Original | Revised |
| --- | --- | --- |
| Correct policy | 33/36 | 33/36 |
| Unsupported refused | 4/8 | 4/8 |
| Fresh holdout | 10/12 | 11/12 |

Cases corrected = 1. Previously correct cases lost = 0. A confident wrong quotation can mislead a customer. Check the specific failures below before relying on this approach for live decisions.

| Request | Expected | Original | Revised |
| --- | --- | --- | --- |
| I've tried ringing the driver for ages with no response. What happens now? | ZPOL-DL-02 | ZPOL-DL-02 | ZPOL-DL-02 |
| The order was still pending restaurant approval when I called it off. When should I see my refund? | ZPOL-RF-02 | ZPOL-RF-02 | ZPOL-RF-02 |
| Checkout failed and my card was charged anyway. When will the charge be undone? | ZPOL-PY-01 | ZPOL-PY-01 | ZPOL-PY-01 |
| As a merchant, what paperwork do I need to contest a cancellation? | ZPOL-RP-07 | ZPOL-RP-07 | ZPOL-RP-07 |
| Can I change the delivery address after the rider leaves the restaurant? | refused | ZPOL-SF-01 | ZPOL-SF-01 |
| My soup arrived sour. How soon do I have to report a quality issue and what should I write? | ZPOL-QL-01 | ZPOL-QL-01 | ZPOL-QL-01 |
| Can I swap my unused gift card for money? | ZPOL-GC-04 | ZPOL-GC-04 | ZPOL-GC-04 |
| How do I know where the courier put my bag if I choose no-contact delivery? | ZPOL-SF-01 | ZPOL-SF-01 | ZPOL-SF-01 |
| I had to cancel halfway through the chef making my meal. How much of the bill is refundable? | ZPOL-RF-03 | ZPOL-RF-03 | ZPOL-RF-03 |
| Our cafe finished several orders last weekend. Which payout cycle covers them? | ZPOL-RP-09 | ZPOL-RP-09 | ZPOL-RP-09 |
| What's the maximum number of vouchers I can enter at checkout for one purchase? | ZPOL-PR-01 | ZPOL-GC-04 | ZPOL-GC-04 |
| There's a debit on my statement but the app never created an order. Do I need to request a reversal? | ZPOL-PY-01 | ZPOL-PY-01 | ZPOL-PY-01 |
| How long can I keep a gift card before it expires? | ZPOL-GC-04 | ZPOL-GC-04 | ZPOL-GC-04 |
| If I mark my allergy in the app, can you promise there won't be cross-contamination? | ZPOL-QL-02 | ZPOL-QL-02 | ZPOL-QL-02 |
| What's the upper limit for paying the rider in cash? | ZPOL-PY-02 | ZPOL-PY-02 | ZPOL-PY-02 |
| What minimum spend qualifies a Gold subscriber for free delivery? | ZPOL-PR-02 | ZPOL-PR-02 | ZPOL-PR-02 |
| How do I transfer my Gold membership to my sister? | refused | ZPOL-PR-02 | ZPOL-PR-02 |
| Does the restaurant have to list the calories of each dish? | refused | ZPOL-RP-09 | ZPOL-RP-09 |
| I ordered at midnight. Why did the rider call to check my address before collecting the food? | ZPOL-SF-02 | ZPOL-SF-02 | ZPOL-SF-02 |
| My bill is Rs 3250 and the COD option is greyed out. Is that because of the amount? | ZPOL-PY-02 | ZPOL-PY-02 | ZPOL-PY-02 |
| I have Gold. How far away can the cafe be for shipping to be free? | ZPOL-PR-02 | ZPOL-PR-02 | ZPOL-PR-02 |
| Can I warn the chef about a nut allergy when paying for my order? | ZPOL-QL-02 | ZPOL-QL-02 | ZPOL-QL-02 |
| Can I combine a first-order discount code with a festival promo code? | ZPOL-PR-01 | ZPOL-PR-01 | ZPOL-PR-01 |
| Is it normal to get a location confirmation call for a late-night delivery? | ZPOL-SF-02 | ZPOL-SF-02 | ZPOL-SF-02 |
| How often should I water a cactus? | refused | refused | refused |
| The takeaway bag was short one paid side dish. How soon can a refund be approved if I report it now? | ZPOL-RF-01 | ZPOL-RF-01 | ZPOL-RF-01 |
| Can I file a food quality complaint three hours after my meal arrived? | ZPOL-QL-01 | ZPOL-QL-01 | ZPOL-QL-01 |
| Do I need access to my old SIM to switch the registered number? | ZPOL-AC-02 | ZPOL-AC-02 | ZPOL-AC-02 |
| What time is sunset in Chennai today? | refused | refused | refused |
| Can I split a single payment across two debit cards? | refused | ZPOL-PY-01 | ZPOL-PY-01 |
| I run a restaurant and want to challenge a cancelled order. What's the filing deadline? | ZPOL-RP-07 | ZPOL-RF-02 | ZPOL-RF-02 |
| Who composed the music for The Four Seasons? | refused | refused | refused |
| I cancelled while the cafe was still deciding whether to accept. Will the whole amount go back on my card? | ZPOL-RF-02 | ZPOL-RF-02 | ZPOL-RF-02 |
| Does the driver send a picture when leaving the food at my doorstep? | ZPOL-SF-01 | ZPOL-SF-01 | ZPOL-SF-01 |
| Can I still get a full refund if I cancel once the kitchen is preparing the food? | ZPOL-RF-03 | ZPOL-RF-03 | ZPOL-RF-03 |
| When will my restaurant be paid for last week's fulfilled orders? | ZPOL-RP-09 | ZPOL-RP-09 | ZPOL-RP-09 |
| Dinner reached me nearly an hour past the ETA. Is there any compensation for the delay? | ZPOL-DL-01 | ZPOL-DL-01 | ZPOL-DL-01 |
| My courier's phone has been switched off for fifteen minutes. Can support send someone else? | ZPOL-DL-02 | ZPOL-DL-02 | ZPOL-DL-02 |
| If I close my account, which records do you keep? | ZPOL-AC-01 | ZPOL-AC-01 | ZPOL-AC-01 |
| How many days will it take to permanently remove my account? | ZPOL-AC-01 | ZPOL-AC-01 | ZPOL-AC-01 |
| Where will the verification codes go when I update my contact number? | ZPOL-AC-02 | ZPOL-AC-02 | ZPOL-AC-02 |
| I ordered noodles but they sent rice instead. Can I get my money back through the app? | ZPOL-RF-01 | ZPOL-PY-01 | ZPOL-PY-01 |
| How late does a delivery have to be before you give me wallet credit? | ZPOL-DL-01 | ZPOL-DL-01 | ZPOL-DL-01 |
| How do I convert a PDF into a spreadsheet? | refused | refused | refused |
| My driver isn't answering any of my calls. How long do I wait before someone else takes over? | ZPOL-DL-02 | ZPOL-DL-02 | ZPOL-DL-02 |
| I cancelled when the app showed ‘preparing your meal’. Am I getting all my money back or just part of it? | ZPOL-RF-03 | ZPOL-RF-03 | ZPOL-RF-03 |
| The drinks were left out of my lunch combo. Am I entitled to a reimbursement? | ZPOL-RF-01 | ZPOL-RF-03 | ZPOL-RF-01 |
| The rider's number keeps going to voicemail. Can customer service arrange a replacement? | ZPOL-DL-02 | ZPOL-DL-02 | ZPOL-DL-02 |
| I stopped the booking before the outlet confirmed it. Is any amount deducted from the refund? | ZPOL-RF-02 | ZPOL-RF-02 | ZPOL-RF-02 |
| The delivery guy has been unreachable for a quarter of an hour. Will you reassign my order? | ZPOL-DL-02 | ZPOL-DL-02 | ZPOL-DL-02 |
| I withdrew my order while the app still said ‘waiting for acceptance’. How many working days for my money to return? | ZPOL-RF-02 | ZPOL-RF-02 | ZPOL-RF-02 |
| My pizza was already in the oven when I cancelled. What's the most I can get back? | ZPOL-RF-03 | ZPOL-RF-03 | ZPOL-RF-03 |
| The chef has begun work on my order. How much would they return if I back out now? | ZPOL-RF-03 | ZPOL-RF-03 | ZPOL-RF-03 |
| I paid for two burgers and got only one. Where do I ask for a refund? | ZPOL-RF-01 | ZPOL-RF-02 | ZPOL-RF-02 |
| They delivered chicken instead of the vegetarian wrap on my receipt. How long does it take to approve a claim for the mix-up? | ZPOL-RF-01 | ZPOL-RF-01 | ZPOL-RF-01 |
| The place hadn't accepted my request yet when I tapped cancel. Where will the money be credited? | ZPOL-RF-02 | ZPOL-RF-02 | ZPOL-RF-02 |
