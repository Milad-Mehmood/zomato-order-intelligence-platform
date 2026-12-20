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
python mlops/drift.py
python scripts/partE_responsible.py
python mlops/pipeline_gates.py
python tests/api_checks.py
python tests/guardrail_checks.py
python tests/support_review.py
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
| partD_review | 9 of 16 policy replies referred for review, including all three incorrect sources |
| drift | Distance PSI 0.003085 before the simulated shift, 4.894525 after |
| partE_responsible | City selection ratio 0.80346 |
| pipeline_gates | Data quality, model and output pass |
| api_checks | Five exact matches, invalid requests rejected and injection refused |
| guardrail_checks | Offline redaction, safety and input checks pass |
| support_review | Eight outside questions refused with confirmation enabled |
| human_review | Eight rated pairs match. A changed question or answer invalidates the comparison. |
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

For a stricter policy check send `{"question":"What does ZPOL-GC-04 say?","require_confirmation":true}`. With this option a conflicting or weak lexical match returns the standard refusal and records the reason in `guardrails.policy_review`. No ticket is automatically opened. The standard endpoint keeps the original evaluation protocol so the rated answers remain comparable. On the same examples used to develop the check, it withheld the three wrong sources and six good ones. It also refused all eight outside questions. Test on independent examples before adoption.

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

The reranked search put the expected document in the first three for 14 of 16 questions. The assistant quoted the expected policy for 13. It occasionally quoted an accurate policy for the wrong situation. In particular, an order cancelled after cooking began received the rule for cancellation before acceptance. A support agent should verify the preparation stage before authorising a refund.

The author rated questions 1–8 on a 1–5 accuracy scale. The final judge matched five ratings exactly and seven within one point. Its mean absolute difference was 0.500 points, compared with 0.750 for raw Qwen. On question 6 the author gave 3 and the final judge gave 5 for quoting the reversal policy. The author’s reasons were not recorded.

The detailed responses and scores are in `reports/partD_judgments.json`. The file `reports/partD_human_scores.json` preserves the eight scores with the exact questions and answers. A normal evaluation reuses those ratings only if the wording still matches. If the output changes, review the new responses in the judgments file and run `python scripts/partD_evaluate.py --human-scores` with eight fresh scores in order. Then rerun the full evaluation to regenerate all report sections.
