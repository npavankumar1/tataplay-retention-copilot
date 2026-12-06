import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

os.makedirs("outputs", exist_ok=True)
SNAP_DATE = pd.Timestamp("2026-03-31")
LEAKAGE_COLS = ["closure_request_logged", "next_cycle_recharge_inr"]


def build_features(sub_df: pd.DataFrame, rec_df: pd.DataFrame) -> pd.DataFrame:
    df = sub_df.copy()
    rec = rec_df.copy()
    rec["recharge_date"] = pd.to_datetime(rec["recharge_date"])
    win_start = SNAP_DATE - pd.Timedelta(days=182)  # Oct 2025 to Mar 2026 (6m window)
    rec_6m = rec[(rec["recharge_date"] >= win_start) & (rec["recharge_date"] <= SNAP_DATE)]

    succ = rec_6m[rec_6m["status"] == "success"].groupby("subscriber_id").agg(
        n_success_6m=("recharge_id", "count"),
        last_success_date=("recharge_date", "max"),
    )
    fail = rec_6m[rec_6m["status"] == "failed"].groupby("subscriber_id").agg(
        n_failed_6m=("recharge_id", "count")
    )

    df = df.merge(succ, on="subscriber_id", how="left").merge(fail, on="subscriber_id", how="left")
    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    df["recency_days"] = (SNAP_DATE - df["last_success_date"]).dt.days
    df = df.drop(columns=["last_success_date"])
    return df


def make_preprocessor(X_sample: pd.DataFrame) -> ColumnTransformer:
    num_cols = X_sample.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X_sample.select_dtypes(exclude=["number"]).columns.tolist()
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def compute_cost(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    missed = int(((y_true == 1) & (y_pred == 0)).sum())
    needless = int(((y_true == 0) & (y_pred == 1)).sum())
    return 1200 * missed + 300 * needless


if __name__ == "__main__":
    sub = pd.read_csv("data/clean/subscribers.csv")
    rec = pd.read_csv("data/clean/recharges.csv")

    df = build_features(sub, rec)
    print("=== FEATURE CHECK ===")
    print("Missing recency_days count:", int(df["recency_days"].isna().sum()))

    y = df["churned"].values
    X_full = df.drop(columns=["subscriber_id", "churned"])

    # Stratified split: 20% test, then 25% of remaining 80% (=20% overall) validation
    X_temp_full, X_test_full, y_temp, y_test, idx_temp, idx_test = train_test_split(
        X_full, y, df.index, test_size=0.20, stratify=y, random_state=42
    )
    X_train_full, X_val_full, y_train, y_val, idx_train, idx_val = train_test_split(
        X_temp_full, y_temp, idx_temp, test_size=0.25, stratify=y_temp, random_state=42
    )

    print(f"Split sizes: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")
    print(f"Churners: train={y_train.sum()}, val={y_val.sum()}, test={y_test.sum()}")

    # 2b. Leakage experiment (evaluated on validation set so test is untouched)
    prep_leak = make_preprocessor(X_train_full)
    rf_leak = Pipeline([("prep", prep_leak), ("clf", RandomForestClassifier(random_state=42))])
    rf_leak.fit(X_train_full, y_train)
    pred_leak = rf_leak.predict(X_val_full)
    print(f"\n=== LEAKAGE EXPERIMENT (VAL) ===")
    print(f"With leakage    -> Accuracy: {accuracy_score(y_val, pred_leak):.3f}, F1: {f1_score(y_val, pred_leak):.3f}")

    X_train = X_train_full.drop(columns=LEAKAGE_COLS)
    X_val = X_val_full.drop(columns=LEAKAGE_COLS)
    X_test = X_test_full.drop(columns=LEAKAGE_COLS)

    # 3. Preprocess without leakage (fitted on train only)
    prep = make_preprocessor(X_train)
    Xt_train = prep.fit_transform(X_train)
    Xt_val = prep.transform(X_val)
    med_age = prep.named_transformers_["num"].named_steps["imputer"].statistics_[
        X_train.select_dtypes(include=["number"]).columns.tolist().index("age")
    ]
    print(f"Without leakage -> Preprocessed columns: {Xt_train.shape[1]}, Median age (train): {med_age:.1f}")

    # 4. Baselines & Decision Tree Depth Sweep
    print("\n=== BASELINES & DEPTH SWEEP ===")
    maj = DummyClassifier(strategy="most_frequent").fit(Xt_train, y_train)
    print(f"Majority baseline Val Accuracy: {accuracy_score(y_val, maj.predict(Xt_val)):.3f}")

    lr_base = LogisticRegression(max_iter=1000, random_state=42).fit(Xt_train, y_train)
    print(f"Default Logistic Regression Val F1: {f1_score(y_val, lr_base.predict(Xt_val)):.3f}")

    dt_unres = DecisionTreeClassifier(random_state=42).fit(Xt_train, y_train)
    print(f"Unrestricted Tree Val F1: {f1_score(y_val, dt_unres.predict(Xt_val)):.3f}")

    rf_def = RandomForestClassifier(random_state=42).fit(Xt_train, y_train)
    print(f"Default Random Forest Val F1: {f1_score(y_val, rf_def.predict(Xt_val)):.3f}")

    for d in range(1, 11):
        dt = DecisionTreeClassifier(max_depth=d, random_state=42).fit(Xt_train, y_train)
        tr_acc = accuracy_score(y_train, dt.predict(Xt_train))
        va_f1 = f1_score(y_val, dt.predict(Xt_val))
        print(f"  Depth {d:2d}: Train Acc={tr_acc:.3f}, Val F1={va_f1:.3f}")

    # 5. Tune with 5-Fold Stratified CV (Train only)
    print("\n=== GRID SEARCH CV (5-FOLD) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_pipe = Pipeline([
        ("prep", make_preprocessor(X_train)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    lr_grid = GridSearchCV(
        lr_pipe, {"clf__C": [0.01, 0.1, 1, 10, 100]}, scoring="f1", cv=cv, n_jobs=-1
    )
    lr_grid.fit(X_train, y_train)
    lr_best_idx = lr_grid.best_index_
    print(
        f"Best LR params: {lr_grid.best_params_} | "
        f"CV F1: {lr_grid.cv_results_['mean_test_score'][lr_best_idx]:.3f} "
        f"(std {lr_grid.cv_results_['std_test_score'][lr_best_idx]:.3f})"
    )

    rf_pipe = Pipeline([
        ("prep", make_preprocessor(X_train)),
        ("clf", RandomForestClassifier(random_state=42)),
    ])
    rf_params = {
        "clf__n_estimators": [50, 100, 200],
        "clf__max_depth": [4, 6, 8, 10, None],
        "clf__max_features": [3, 5, "sqrt"],
    }
    rf_grid = GridSearchCV(rf_pipe, rf_params, scoring="f1", cv=cv, n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    rf_best_idx = rf_grid.best_index_
    print(
        f"Best RF params: {rf_grid.best_params_} | "
        f"CV F1: {rf_grid.cv_results_['mean_test_score'][rf_best_idx]:.3f} "
        f"(std {rf_grid.cv_results_['std_test_score'][rf_best_idx]:.3f})"
    )

    # 6. Threshold by cost on Validation
    print("\n=== VALIDATION THRESHOLD TUNING ===")
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    def find_best_threshold(model, X_v, y_v):
        probs = model.predict_proba(X_v)[:, 1]
        best_t, best_c = 0.5, float("inf")
        for t in thresholds:
            preds = (probs >= t).astype(int)
            c = compute_cost(y_v, preds)
            if c < best_c:
                best_c, best_t = c, float(t)
        return best_t, best_c

    lr_thresh, lr_val_cost = find_best_threshold(lr_grid.best_estimator_, X_val, y_val)
    rf_thresh, rf_val_cost = find_best_threshold(rf_grid.best_estimator_, X_val, y_val)
    print(f"LR best val threshold: {lr_thresh:.2f} -> Val Cost: INR {lr_val_cost:,}")
    print(f"RF best val threshold: {rf_thresh:.2f} -> Val Cost: INR {rf_val_cost:,}")

    # 6b. Evaluate both on Test set once
    print("\n=== TEST SET EVALUATION (ONCE) ===")
    lr_test_probs = lr_grid.best_estimator_.predict_proba(X_test)[:, 1]
    lr_test_preds = (lr_test_probs >= lr_thresh).astype(int)

    rf_test_probs = rf_grid.best_estimator_.predict_proba(X_test)[:, 1]
    rf_test_preds = (rf_test_probs >= rf_thresh).astype(int)

    print(
        f"Random Forest       -> Recall: {recall_score(y_test, rf_test_preds):.3f}, "
        f"F1: {f1_score(y_test, rf_test_preds):.3f}, Cost: INR {compute_cost(y_test, rf_test_preds):,}"
    )
    print(
        f"Logistic Regression -> Recall: {recall_score(y_test, lr_test_preds):.3f}, "
        f"F1: {f1_score(y_test, lr_test_preds):.3f}, Cost: INR {compute_cost(y_test, lr_test_preds):,}"
    )
    print(f"No action cost: INR {compute_cost(y_test, np.zeros_like(y_test)):,}")
    print(f"Offer all cost: INR {compute_cost(y_test, np.ones_like(y_test)):,}")

    # Select model using validation cost
    if lr_val_cost <= rf_val_cost:
        selected_name = "LogisticRegression"
        selected_model = lr_grid.best_estimator_
        selected_thresh = lr_thresh
        selected_probs = lr_test_probs
        selected_preds = lr_test_preds
    else:
        selected_name = "RandomForest"
        selected_model = rf_grid.best_estimator_
        selected_thresh = rf_thresh
        selected_probs = rf_test_probs
        selected_preds = rf_test_preds

    print(f"\nSelected Model (by validation cost): {selected_name} (threshold={selected_thresh:.2f})")

    # 7. Explainability: Top 5 RF features & LR coefficients
    feat_names = rf_grid.best_estimator_.named_steps["prep"].get_feature_names_out()
    rf_importances = pd.Series(
        rf_grid.best_estimator_.named_steps["clf"].feature_importances_, index=feat_names
    ).sort_values(ascending=False)
    print("\nTop 5 Random Forest Features:")
    for k, v in rf_importances.head(5).items():
        print(f"  {k}: {v:.4f}")

    lr_coefs = pd.Series(
        lr_grid.best_estimator_.named_steps["clf"].coef_[0], index=feat_names
    ).sort_values(key=abs, ascending=False)
    print("\nTop 5 Logistic Regression Coefficients:")
    for k, v in lr_coefs.head(5).items():
        print(f"  {k}: {v:+.4f}")

    # Save, reload, verify
    artifact = {
        "model": selected_model,
        "model_name": selected_name,
        "threshold": selected_thresh,
        "feature_columns": X_train.columns.tolist(),
    }
    joblib.dump(artifact, "outputs/churn_model.joblib")
    reloaded = joblib.load("outputs/churn_model.joblib")
    reloaded_probs = reloaded["model"].predict_proba(X_test)[:, 1]
    assert np.allclose(selected_probs, reloaded_probs), "Reloaded predictions mismatch!"
    print("\nVerified: Reloaded model predictions match identically!")

    test_scores = pd.DataFrame({
        "subscriber_id": df.loc[idx_test, "subscriber_id"].values,
        "actual_churn": y_test,
        "churn_prob": np.round(selected_probs, 6),
        "predicted_churn": selected_preds,
    })
    test_scores.to_csv("outputs/test_scores.csv", index=False)
    print(f"Saved outputs/test_scores.csv with {len(test_scores)} rows.")
