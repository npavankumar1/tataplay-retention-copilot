import os
import re
import sqlite3
import pandas as pd
import numpy as np

os.makedirs("data/clean", exist_ok=True)

# 1. Load Raw Data
sub_raw = pd.read_csv("data/raw/subscribers.csv")
rec_raw = pd.read_csv("data/raw/recharges.csv")
plans_raw = pd.read_csv("data/raw/plans.csv")

print("=== RAW AUDIT: SUBSCRIBERS ===")
print("Shape:", sub_raw.shape)
print("Dtypes:\n", sub_raw.dtypes)
print("Missing count & %:")
for col in sub_raw.columns:
    cnt = sub_raw[col].isna().sum()
    pct = round(cnt / len(sub_raw) * 100, 2)
    print(f"  {col}: {cnt} ({pct}%)")

print("\n=== RAW AUDIT: RECHARGES ===")
print("Shape:", rec_raw.shape)
print("Dtypes:\n", rec_raw.dtypes)
print("Missing count & %:")
for col in rec_raw.columns:
    cnt = rec_raw[col].isna().sum()
    pct = round(cnt / len(rec_raw) * 100, 2)
    print(f"  {col}: {cnt} ({pct}%)")

# 2. Clean Subscribers (no missing values filled)
sub = sub_raw.drop_duplicates().copy()

city_map = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
}
sub["city"] = sub["city"].astype(str).str.strip().str.lower().map(city_map)

ar_map = {
    "yes": "Yes", "y": "Yes", "1": "Yes", "true": "Yes",
    "no": "No", "n": "No", "0": "No", "false": "No",
}
sub["auto_renew"] = sub["auto_renew"].astype(str).str.strip().str.lower().map(ar_map)

sub["age"] = pd.to_numeric(sub["age"], errors="coerce")
out_of_range = ((sub["age"] < 10) | (sub["age"] > 100)).sum()
sub.loc[(sub["age"] < 10) | (sub["age"] > 100), "age"] = np.nan

print("\n=== CLEAN SUBSCRIBERS CHECK ===")
print("Rows:", len(sub), "| Out-of-range ages set to NaN:", out_of_range)
print("Cities:\n", sub["city"].value_counts().to_dict())
print("Auto-renew:\n", sub["auto_renew"].value_counts().to_dict())
print("Churned:", int(sub["churned"].sum()), f"({sub['churned'].mean()*100:.2f}%)")

# 3. Clean Recharges (no missing values filled except rebuilding non-numeric text amounts)
rec = rec_raw.drop_duplicates().copy()
valid_subs = set(sub["subscriber_id"])
unknown_cnt = (~rec["subscriber_id"].isin(valid_subs)).sum()
rec = rec[rec["subscriber_id"].isin(valid_subs)].copy()

rec["status"] = rec["status"].astype(str).str.strip().str.lower()

sub_monthly = sub.set_index("subscriber_id")["monthly_recharge_inr"].to_dict()
rebuilt_count = 0

def parse_amount(row):
    global rebuilt_count
    val = str(row["amount_inr"]).strip()
    try:
        num = float(val)
        if np.isnan(num):
            return np.nan
        return int(round(num)) if num.is_integer() else num
    except ValueError:
        # Rebuild text/corrupted amounts from subscriber's monthly_recharge_inr
        rebuilt_count += 1
        return sub_monthly[row["subscriber_id"]]

rec["amount_inr"] = rec.apply(parse_amount, axis=1)
rec["recharge_date"] = pd.to_datetime(rec["recharge_date"]).dt.strftime("%Y-%m-%d")

print("\n=== CLEAN RECHARGES CHECK ===")
print("Rows:", len(rec), "| Unknown subs removed:", unknown_cnt, "| Rebuilt amounts:", rebuilt_count)
print("Status counts:\n", rec["status"].value_counts().to_dict())
success_sum = rec.loc[rec["status"] == "success", "amount_inr"].sum()
print("Total successful recharge amount INR:", int(success_sum))

# Save clean CSVs
sub.to_csv("data/clean/subscribers.csv", index=False)
rec.to_csv("data/clean/recharges.csv", index=False)
plans_raw.to_csv("data/clean/plans.csv", index=False)

# 4. Store in SQLite & Run 4 Queries
db_path = "data/tataplay.db"
if os.path.exists(db_path):
    os.remove(db_path)

conn = sqlite3.connect(db_path)
sub.to_sql("subscribers", conn, index=False, if_exists="replace")
rec.to_sql("recharges", conn, index=False, if_exists="replace")
plans_raw.to_sql("plans", conn, index=False, if_exists="replace")

with open("sql/queries.sql", "r", encoding="utf-8") as f:
    sql_text = f.read()

queries = [q.strip() for q in sql_text.split(";") if q.strip()]
for idx, q in enumerate(queries, 1):
    df_q = pd.read_sql_query(q, conn)
    print(f"\n--- SQL Q{idx} ---")
    if idx == 1:
        print(df_q.to_string(index=False))
        # Confirm Premium row with pandas
        merged = rec[rec["status"] == "success"].merge(sub, on="subscriber_id").merge(plans_raw, on="plan_id")
        prem = merged[merged["plan_name"] == "Premium"]
        print("Pandas check Premium:", prem["amount_inr"].sum(), round(prem["amount_inr"].mean(), 2), prem["subscriber_id"].nunique())
    elif idx == 2:
        print("Total never recharged:", len(df_q), "| With tenure 0:", int((df_q["tenure_months"] == 0).sum()))
    elif idx == 3:
        r1 = df_q[df_q["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
        print("Rank-1 counts per city:", r1)
    elif idx == 4:
        print(df_q.to_string(index=False))

conn.close()
print("\nPart A completed successfully!")
