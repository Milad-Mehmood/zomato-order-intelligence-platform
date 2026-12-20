# Zomato Order Intelligence Platform

**Milad Mehmood Zargar** · Machine learning capstone · December 2026

A customer wants to know when dinner will arrive. A support team needs to decide which orders warrant a call. This project uses one synthetic order history to answer both questions at checkout. A separate policy assistant handles support questions. All data and policies are fictional.

| Decision | Evidence from the held-out orders | Operational implication |
|---|---|---|
| Display an ETA | Lasso RMSE 5.58 min vs 14.75 for the mean baseline | Missing distance raises RMSE to 14.16 min. Ask for a location before promising a precise time. |
| Contact a customer | XGBoost PR-AUC 0.343, threshold 0.59 | Estimated error cost ₹5,274 per 1,000 orders. Use the flag for review only. |
| Replace the classifier | Neural PR-AUC 0.297 and ₹5,638 per 1,000 | Keep the smaller operating cost of the tree classifier. |

## Reproduce from the repository root

The tested environment is Linux x86-64, Python 3.12 and CPU PyTorch. Use a fresh virtual environment. The XGBoost CPU wheel is Linux-specific. For Intel Macs use a Linux CPU runtime. The first support run downloads public weights. Allow several GB of free memory and disk space. No credentials are needed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
python data/generate_data.py
python scripts/partA_clean_and_audit.py
python scripts/partB_eta.py
python scripts/partB_cancel.py
python scripts/partB_calibration.py
python scripts/partB_neural.py
python scripts/partC_customer_intelligence.py
python scripts/partD_build_index.py
python scripts/partD_evaluate.py
python scripts/partD_review.py
python scripts/partD_challenge.py
python mlops/drift.py
python scripts/partE_responsible.py
python mlops/pipeline_gates.py
python tests/api_checks.py
python tests/guardrail_checks.py
python tests/support_review.py
python tests/shortlist_checks.py
python tests/human_review.py
python tests/repository_checks.py
python scripts/partE_monitor.py
```

| Command in order | What to check in the output |
|---|---|
| generate_data | 12,400 orders, 400 duplicates, 19,694 ratings |
| partA_clean_and_audit | 11,960 clean orders, 9,568 train and 2,392 test |
| partB_eta | Lasso, RMSE 5.58199, full column rank with intercept |
| partB_cancel | XGBoost, threshold 0.59, INR 5,273.83 per 1,000 |
| partB_calibration | Brier score 0.16242, average score 36.17% vs 6.56% cancelled |
| partB_neural | 4,609 parameters, best checkpoint at epoch 6 |
| partC_customer_intelligence | Three segments, recommendation RMSE 1.00545 |
| partD_build_index | 18 unit vectors of dimension 384, refund-only query |
| partD_evaluate | 54% zero-shot and 88% few-shot accuracy, 16 policy queries and eight out-of-scope checks |
| partD_review | Diagnostic on archived responses identifies the original three incorrect sources |
| partD_challenge | Paired results for 36 development paraphrases, eight unsupported requests and 12 holdout cases |
| drift | Distance PSI 0.003085 before the simulated shift, 4.894525 after |
| partE_responsible | City selection ratio 0.80346 |
| pipeline_gates | Data quality, model and output pass |
| api_checks | Five exact matches, invalid requests rejected and injection refused |
| guardrail_checks | Offline redaction, safety and input checks pass |
| support_review | Eight outside questions refused with confirmation enabled |
| shortlist_checks | Selection rules pass and the three original mistakes return the expected policy via FastAPI |
| human_review | Eight question and answer pairs verified. Changed wording invalidates only the affected rating. |
| repository_checks | Training counts, hashes, all 91 operating points and saved metrics verified |
| partE_monitor | 200 calls, P50/P95/P99 in milliseconds and 20 sample records |

To exercise the failure path separately, run `python mlops/pipeline_gates.py --fail-demo`. Expect exit 1 for a constant item count. All randomised experiments use seed 42 apart from the supplied generator. Timings depend on the machine. Only load model files from trusted sources.

## Run the API

After building the index, run `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. Open the local server's `/docs` for the interactive schema. GET /, /health and /info give a welcome message, health and model details. POST either /predict/eta or /predict/cancel-risk with this synthetic order.

```json
{"restaurant_id":72,"order_ts":"2026-01-22T18:56:00","city":"Hyderabad","items":3,"order_value_inr":566,"distance_km":3.63,"rider_load":1,"weather":"rain","payment_mode":"card","promo_used":0}
```

POST /support/ask accepts `{"question":"What does ZPOL-GC-04 say?"}`. Policy retrieval uses sentence-transformers/all-MiniLM-L6-v2 with mean pooling, BM25, reciprocal rank fusion and cross-encoder/ms-marco-MiniLM-L-6-v2. Qwen/Qwen2.5-0.5B-Instruct runs locally for classification, generation and judging. The code loads these through Transformers. To use pre-downloaded checkpoints, set SUPPORT_MODELS to a directory containing the three subfolders named after the last component of each model ID. Rebuild the ignored Chroma store after cloning. Without an index the assistant refuses policy queries. Docker was unavailable here. The verification log records the local Uvicorn check.

The field `cancel_probability` is the output of a class-weighted classifier. The calibration audit shows it overstates observed cancellation rates. Use the flag to prioritise review and avoid presenting the score as a percentage risk.

For a stricter policy check send `{"question":"What does ZPOL-GC-04 say?","require_confirmation":true}`. With this option a conflicting or weak lexical match returns the standard refusal and records the reason in `guardrails.policy_review`. No ticket is automatically opened. Strict mode checks the original neural choice, so a promotion cannot confirm itself. On the same examples used to develop the check, it withheld the three wrong sources and six good ones. It also refused all eight outside questions. Test on independent examples before adoption.

## Repository guide

- `data/` contains the source generator, eight generated files, split files and out-of-scope questions. The *_imputed files support the statistical audit. Model pipelines use train.csv and test.csv with missing values intact.
- `src/` holds reusable cleaning, feature, modelling and customer analysis code. `scripts/` runs the experiments. `experiments/` records ETA candidates and the cost sweep. `models/` holds the two pipelines, confidence summary, threshold and neural checkpoint.
- `app/`, `prompts/` and `guardrails/` implement inference and policy support. `mlops/` and `tests/` cover drift, monitoring, release decisions and service checks.
- `reports/` contains the seven primary reports and supporting tables. `docs/` contains model cards, decisions, risks and verification evidence. Logs and the vector index are rebuilt locally.

## Data dictionary

| **File** | **Columns and meaning** |
| --- | --- |
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to `customers.csv`; `restaurant_id` joins to `restaurants.csv`; `order_ts` order time, stored as text in **two formats** (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`); `city` with inconsistent case, stray spaces and the spelling "Bangalore"; `items` number of items; `order_value_inr` basket value in Indian Rupees, some rows stored as text such as `INR 1,240`; `distance_km` restaurant-to-customer distance; `prep_time_min` kitchen preparation time; `rider_load` orders already assigned to the rider; `weather` (`clear`, `rain`, `heavy_rain`, or the text `NA`); `payment_mode`; `promo_used` (0/1); `delivery_time_min` **target of Part B, Stage 1 (ETA)**; `cancelled` (0/1) **target of Part B, Stage 2 (cancellation risk)**; `refund_issued` (0/1) recorded after the order outcome. |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C). |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1 to 5). A separate rating panel: `user_id` is **not** the `customer_id` of `customers.csv`. |
| `tickets.csv` | `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`). |
| `help_center.json`, `golden_set.json` | 18 policy documents (`doc_id`, `text`) and 16 questions with the `expected_doc_id` that answers each. |
| `anomaly_truth.csv` | `order_id` of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Use it only to score anomaly detectors in Part C. |

The supplied data dictionary above describes the raw inputs. In the derived orders, is_value_outlier marks values outside the training IQR fences. The 120 abnormal orders are preserved until scoring. Restaurant and customer IDs refer to synthetic records. The rating panel has a different user namespace.

## Review and limitations

AI tools assisted with implementation, testing and draft interpretations. The generator and dictionary come from the assignment. The repository records actual experiment outputs. The work started on 20 December and cannot show eight distinct development days. None of these synthetic results establishes performance for real customers.

## Policy assistant audit

The original cross-encoder put the correct policy in the first three for 14 of 16 questions. It chose the right first result for 13. The original reports, responses and human ratings are preserved in `reports/baseline/` from commit `ffa3f68`.

The default assistant still starts with the best of the four required retrievers. It now compares the ten candidates with the existing vocabulary used for policy review. The vocabulary groups related expressions and was informed by earlier errors. An alternative must win the lexical comparison outright and share two distinct concepts with the request or match an explicit policy code. A tie, weak evidence or a candidate outside the shortlist leaves the first result unchanged. The dense refusal cutoff applies before selection. The serving code reads neither evaluation labels nor human scores.

The new results are in `reports/partD_support_assistant.md`. The separate test in `reports/partD_challenge.md` compares both approaches on new wording. The first set exposed a regression from counting a word and its concept twice. The second set was held back until the rule was fixed. Both sets are synthetic.

| Correct outcomes | Original | Revised |
| --- | --- | --- |
| Original policy questions | 13/16 | 16/16 |
| Development paraphrases | 33/36 | 33/36 |
| Separate holdout paraphrases | 10/12 | 11/12 |
| New unsupported requests refused | 4/8 | 4/8 |

The holdout gain came from recognising drinks left out of a combo. The system still misread a partial delivery of two burgers as a cancellation. One extra correct response is weak evidence of wider improvement. The default assistant also answered four unsupported requests. Keep human oversight for decisions about refunds.

The final judge matched four of eight human scores exactly and five within one point. Its mean absolute difference rose from 0.500 to 1.000. Verbatim policy matching earns maximum automated credit even when the human rating is lower.

The original ratings remain attached to the original responses. The current ratings in `reports/partD_human_scores.json` reuse the five unchanged pairs and include fresh ratings for Q1, Q3 and Q5. The comparison is reproducible from the saved scores. A new run clears a score if the corresponding question or answer changes. After reviewing any new output, use `python scripts/partD_evaluate.py --rate QUESTION SCORE` for each changed pair. Both values are integers, with questions numbered 1–8 and scores ranging from 1 to 5.
