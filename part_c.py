import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sub = pd.read_csv("data/clean/subscribers.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")

# ==========================================
# 1. K-MEANS CLUSTERING (K = 2 to 8)
# ==========================================
cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler()
X_clust = scaler.fit_transform(sub[cluster_cols])

print("=== K-MEANS SWEEP (K=2..8) ===")
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_clust)
    sil = silhouette_score(X_clust, labels)
    print(f"K={k}: inertia={km.inertia_:.1f}, silhouette={sil:.3f}")

# Chosen K = 4 (strong elbow drop, balanced silhouette ~0.340, clear 4-way business segmentation)
CHOSEN_K = 4
km_best = KMeans(n_clusters=CHOSEN_K, random_state=42, n_init=10)
sub["cluster_id"] = km_best.fit_predict(X_clust)

profile = (
    sub.groupby("cluster_id")
    .agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    .reset_index()
)

premium_cid = int(profile.loc[profile["mean_recharge"].idxmax(), "cluster_id"])
atrisk_cid = int(profile.loc[profile["churn_rate"].idxmax(), "cluster_id"])

seg_names = {}
for _, row in profile.iterrows():
    cid = int(row["cluster_id"])
    if cid == premium_cid:
        seg_names[cid] = "Premium"
    elif cid == atrisk_cid:
        seg_names[cid] = "At-Risk"
    elif row["mean_tenure"] >= profile["mean_tenure"].median():
        seg_names[cid] = "Loyal Standard"
    else:
        seg_names[cid] = "Casual Low-Spend"

profile["segment_name"] = profile["cluster_id"].map(seg_names)
sub["segment"] = sub["cluster_id"].map(seg_names)

print(f"\n=== SEGMENT PROFILES (K={CHOSEN_K}) ===")
print(profile.to_string(index=False))

# Manual vs predict assignment for new subscriber (tenure=4, hours=15, recharge=520)
new_point = np.array([[4.0, 15.0, 520.0]])
new_scaled = (new_point - scaler.mean_) / scaler.scale_
dists = np.linalg.norm(km_best.cluster_centers_ - new_scaled, axis=1)
manual_cid = int(np.argmin(dists))
pred_cid = int(km_best.predict(new_scaled)[0])
assert manual_cid == pred_cid
print(
    f"\nNew subscriber (4m, 15h, INR 520) -> Scaled: {np.round(new_scaled[0], 3)} | "
    f"Manual cluster={manual_cid}, predict()={pred_cid} ({seg_names[pred_cid]})"
)

sub[["subscriber_id", "cluster_id", "segment"]].to_csv("outputs/segments.csv", index=False)
print(f"Saved outputs/segments.csv with {len(sub)} rows.")

# ==========================================
# 2. COLLINEARITY, RIDGE & LASSO REGRESSION
# ==========================================
corr_cols = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
corr_mat = sub[corr_cols].corr()
print("\n=== COLLINEARITY PAIRS (> 0.90) ===")
for i in range(len(corr_cols)):
    for j in range(i + 1, len(corr_cols)):
        val = corr_mat.iloc[i, j]
        if abs(val) > 0.90:
            print(f"  {corr_cols[i]} & {corr_cols[j]}: {val:.3f}")

# Prepare regression dataset (rows with non-null next_cycle_recharge_inr: 1,886 rows -> 1,508 train / 378 test)
reg_df = sub.dropna(subset=["next_cycle_recharge_inr"]).copy()
reg_num_cols = [
    "tenure_months",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
reg_cat_cols = ["city", "plan_id", "auto_renew"]

X_reg_raw = reg_df[reg_num_cols + reg_cat_cols]
y_reg = reg_df["next_cycle_recharge_inr"].values

X_r_tr, X_r_te, y_r_tr, y_r_te = train_test_split(
    X_reg_raw, y_reg, test_size=0.20, random_state=42
)
print(f"\nRegression split: train={len(X_r_tr)}, test={len(X_r_te)}")

r_scaler = StandardScaler()
r_ohe = OneHotEncoder(drop="first", sparse_output=False)

X_tr_num = r_scaler.fit_transform(X_r_tr[reg_num_cols])
X_te_num = r_scaler.transform(X_r_te[reg_num_cols])
X_tr_cat = r_ohe.fit_transform(X_r_tr[reg_cat_cols])
X_te_cat = r_ohe.transform(X_r_te[reg_cat_cols])

X_tr_mat = np.hstack([X_tr_num, X_tr_cat])
X_te_mat = np.hstack([X_te_num, X_te_cat])
all_reg_names = reg_num_cols + r_ohe.get_feature_names_out(reg_cat_cols).tolist()

ols = LinearRegression().fit(X_tr_mat, y_r_tr)
ridge = Ridge(alpha=10.0, random_state=42).fit(X_tr_mat, y_r_tr)
lasso = Lasso(alpha=1.0, random_state=42, max_iter=5000).fit(X_tr_mat, y_r_tr)

print("\n=== SPEND REGRESSION MODELS ===")
print(f"Linear Regression Test R2: {r2_score(y_r_te, ols.predict(X_te_mat)):.4f}")
print(f"Ridge (alpha=10.0) Test R2: {r2_score(y_r_te, ridge.predict(X_te_mat)):.4f}")
print(f"Lasso (alpha=1.0)  Test R2: {r2_score(y_r_te, lasso.predict(X_te_mat)):.4f}")

zero_feats = [name for name, coef in zip(all_reg_names, lasso.coef_) if np.isclose(coef, 0.0, atol=1e-4)]
print("Lasso zeroed features:", zero_feats)

# 2b. Stability test on 5 x 80% subsamples of training rows
hours_idx = all_reg_names.index("hours_watched_per_week")
ols_coefs, ridge_coefs = [], []
rng = np.random.RandomState(42)
for _ in range(5):
    sub_idx = rng.choice(len(X_tr_mat), size=int(0.8 * len(X_tr_mat)), replace=False)
    m_ols = LinearRegression().fit(X_tr_mat[sub_idx], y_r_tr[sub_idx])
    m_ridge = Ridge(alpha=10.0, random_state=42).fit(X_tr_mat[sub_idx], y_r_tr[sub_idx])
    ols_coefs.append(m_ols.coef_[hours_idx])
    ridge_coefs.append(m_ridge.coef_[hours_idx])

print(
    f"Stability (hours_watched_per_week pop std across 5 subsamples) -> "
    f"Linear: {np.std(ols_coefs, ddof=0):.2f}, Ridge: {np.std(ridge_coefs, ddof=0):.2f}"
)

# ==========================================
# 3. REVENUE AT RISK (TOP 15 TEST SUBSCRIBERS)
# ==========================================
test_full = test_scores.merge(sub, on="subscriber_id", how="left")
X_test_all_num = r_scaler.transform(test_full[reg_num_cols])
X_test_all_cat = r_ohe.transform(test_full[reg_cat_cols])
X_test_all_mat = np.hstack([X_test_all_num, X_test_all_cat])

test_full["predicted_next_recharge_inr"] = np.round(ridge.predict(X_test_all_mat), 2)
test_full["revenue_at_risk_inr"] = np.round(
    test_full["churn_prob"] * test_full["predicted_next_recharge_inr"], 2
)

top15 = (
    test_full.sort_values("revenue_at_risk_inr", ascending=False)
    .head(15)[
        [
            "subscriber_id",
            "segment",
            "churn_prob",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
            "actual_churn",
        ]
    ]
    .reset_index(drop=True)
)
top15.to_csv("outputs/retention_priority.csv", index=False)

print("\n=== TOP 15 REVENUE AT RISK ===")
print(top15.to_string(index=False))
print(f"Churned count in Top 15: {int(top15['actual_churn'].sum())} / 15")
