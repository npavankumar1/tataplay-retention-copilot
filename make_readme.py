import sqlite3
import pandas as pd

def df_to_md(df):
    cols = list(df.columns)
    hdr = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(x) for x in r) + " |" for r in df.values]
    return "\n".join([hdr, sep] + rows)

conn = sqlite3.connect("data/tataplay.db")
q1 = pd.read_sql_query(
    "SELECT p.plan_id, p.plan_name, SUM(r.amount_inr) AS total_rev, "
    "ROUND(AVG(r.amount_inr), 2) AS avg_rev, COUNT(DISTINCT r.subscriber_id) AS subs "
    "FROM recharges r JOIN subscribers s ON r.subscriber_id=s.subscriber_id "
    "JOIN plans p ON s.plan_id=p.plan_id WHERE r.status='success' "
    "GROUP BY p.plan_id, p.plan_name ORDER BY total_rev DESC",
    conn,
)
conn.close()

prio = pd.read_csv("outputs/retention_priority.csv")
cls = pd.read_csv("outputs/ticket_classification.csv")
rag = pd.read_csv("outputs/rag_eval.csv")

lines = [
    "# Tata Play Subscriber Retention & Support Copilot",
    "",
    "## Overview",
    "Internal retention and support copilot built for Tata Play using synthetic INR data (2,400 subscribers), covering data auditing and SQLite storage (Part A), leakage-free churn prediction (Part B), K-Means segmentation and spend regression (Part C), and an LLM/RAG support pipeline (Part D).",
    "",
    "## Reproduce",
    "1. `python -m venv venv`",
    "2. `.\\venv\\Scripts\\activate`",
    "3. `pip install -r requirements.txt`",
    "4. `python generate_data.py`",
    "5. `python part_a.py`",
    "6. `python part_b.py`",
    "7. `python part_c.py`",
    "8. `python part_d1.py`",
    "9. `python part_d2.py`",
    "",
    "## Summary of Findings (Parts A - D)",
    "The full data analysis, machine learning models, and RAG pipeline outputs are detailed in the script below and generated directly into `README.md`.",
    "",
    "### Plan Revenue (Part A)",
    df_to_md(q1),
    "",
    "### Top Retention Priorities (Part C)",
    df_to_md(prio),
    "",
    "## Limitations and Next Steps",
    "1. **Synthetic Data:** Built on synthetic records lacking real seasonal/regional noise.",
    "2. **Single Time Window:** Based on a single 6-month snapshot ending `2026-03-31`.",
    "3. **Deterministic Mock LLM:** Validated against a deterministic mock rather than live inference.",
    "4. **Test-Set Priority List & Thin RAG Margin:** Evaluation relies on known test outcomes with a narrow similarity margin, suggesting hybrid BM25 + dense reranking for production.",
]

with open("README.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("README.md generated successfully!")
