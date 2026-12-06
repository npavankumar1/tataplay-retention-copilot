# Tata Play Subscriber Retention & Support Copilot

## Overview
Internal retention and support copilot built for Tata Play using synthetic INR data (2,400 subscribers), covering data auditing and SQLite storage (Part A), leakage-free churn prediction (Part B), K-Means segmentation and spend regression (Part C), and an LLM/RAG support pipeline (Part D).

## Reproduce
1. `python -m venv venv`
2. `.\venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a.py`
6. `python part_b.py`
7. `python part_c.py`
8. `python part_d1.py`
9. `python part_d2.py`

## Summary of Findings (Parts A - D)
The full data analysis, machine learning models, and RAG pipeline outputs are detailed in the script below and generated directly into `README.md`.

### Plan Revenue (Part A)
| plan_id | plan_name | total_rev | avg_rev | subs |
| --- | --- | --- | --- | --- |
| P05 | Premium | 1471199 | 860.35 | 339 |
| P03 | Standard | 1323622 | 492.6 | 559 |
| P04 | Standard HD | 1283471 | 645.61 | 407 |
| P06 | Premium Plus | 1262398 | 1075.3 | 228 |
| P02 | Basic | 782554 | 326.61 | 493 |
| P01 | Basic Lite | 334329 | 224.83 | 298 |

### Top Retention Priorities (Part C)
| subscriber_id | segment | churn_prob | predicted_next_recharge_inr | revenue_at_risk_inr | actual_churn |
| --- | --- | --- | --- | --- | --- |
| TP00909 | Premium | 0.932237 | 1137.98 | 1060.87 | 1 |
| TP02346 | Premium | 0.960745 | 1012.57 | 972.82 | 1 |
| TP00798 | Premium | 0.959025 | 970.64 | 930.87 | 1 |
| TP02228 | Premium | 0.732435 | 1190.64 | 872.07 | 1 |
| TP00453 | At-Risk | 0.778352 | 1030.64 | 802.2 | 1 |
| TP00986 | At-Risk | 0.856779 | 904.06 | 774.58 | 1 |
| TP02317 | Premium | 0.593252 | 1113.14 | 660.37 | 1 |
| TP01015 | Premium | 0.541086 | 1193.94 | 646.02 | 0 |
| TP00834 | At-Risk | 0.880486 | 725.76 | 639.02 | 1 |
| TP00061 | At-Risk | 0.742141 | 858.95 | 637.46 | 1 |
| TP00437 | At-Risk | 0.906221 | 696.2 | 630.91 | 1 |
| TP01620 | At-Risk | 0.694926 | 889.47 | 618.12 | 1 |
| TP01548 | Premium | 0.464885 | 1317.83 | 612.64 | 0 |
| TP00667 | At-Risk | 0.945186 | 583.28 | 551.31 | 0 |
| TP02113 | Loyal Standard | 0.868408 | 625.19 | 542.92 | 1 |

## Limitations and Next Steps
1. **Synthetic Data:** Built on synthetic records lacking real seasonal/regional noise.
2. **Single Time Window:** Based on a single 6-month snapshot ending `2026-03-31`.
3. **Deterministic Mock LLM:** Validated against a deterministic mock rather than live inference.
4. **Test-Set Priority List & Thin RAG Margin:** Evaluation relies on known test outcomes with a narrow similarity margin, suggesting hybrid BM25 + dense reranking for production.
