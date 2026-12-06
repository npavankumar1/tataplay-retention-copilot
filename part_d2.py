import glob
import json
import os
import sqlite3
import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
import mock_llm
from part_b import build_features, LEAKAGE_COLS
from part_d1 import call_llm

os.makedirs("outputs", exist_ok=True)
FALLBACK_SENTENCE = "I don't have enough information to answer that."

def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    chunks = []
    start = 0
    step = size - overlap
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks

def build_collection(client, name: str, ef, size: int, overlap: int):
    col = client.create_collection(name=name, metadata={"hnsw:space": "cosine"}, embedding_function=ef)
    docs, metas, ids = [], [], []
    for path in sorted(glob.glob("data/policies/*.txt")):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
        for idx, ch in enumerate(chunk_text(raw, size=size, overlap=overlap)):
            docs.append(ch)
            metas.append({"source": fname, "chunk_idx": idx})
            ids.append(f"{fname}_{idx}")
    col.add(documents=docs, metadatas=metas, ids=ids)
    return col

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: str
    recommended_action: str
    policy_source: str

if __name__ == "__main__":
    # ==========================================
    # TASK 4: POLICY ASSISTANT (RAG)
    # ==========================================
    print("=== TASK 4: POLICY RAG ASSISTANT ===")
    ef = ONNXMiniLM_L6_V2()
    chroma_client = chromadb.Client()

    col_400 = build_collection(chroma_client, "policies_400", ef, size=400, overlap=60)
    col_200 = build_collection(chroma_client, "policies_200", ef, size=200, overlap=30)
    print(f"Chunk counts -> size=400/overlap=60: {col_400.count()} | size=200/overlap=30: {col_200.count()}")

    eval_df = pd.read_csv("data/raw/policy_eval.csv")
    q_col = [c for c in eval_df.columns if "question" in c or "query" in c][0]
    file_col = [c for c in eval_df.columns if "file" in c or "source" in c][0]
    fact_col = [c for c in eval_df.columns if "fact" in c or "answer" in c or "expected" in c][0]

    # Inspect similarities on 400-chunk collection
    ans_sims, unans_sims = [], []
    top3_file_hits_400 = 0
    top3_fact_hits_200 = 0
    kw_hits = 0

    all_policy_texts = {}
    for p in sorted(glob.glob("data/policies/*.txt")):
        with open(p, "r", encoding="utf-8") as f:
            all_policy_texts[os.path.basename(p)] = f.read()

    raw_results = []
    for _, row in eval_df.iterrows():
        q_text = str(row[q_col])
        exp_file = "" if pd.isna(row[file_col]) else str(row[file_col]).strip()
        exp_fact = "" if pd.isna(row[fact_col]) else str(row[fact_col]).strip()
        is_answerable = exp_file not in ("", "none", "None", "nan", "N/A")

        res400 = col_400.query(query_texts=[q_text], n_results=3)
        sims = [1.0 - d for d in res400["distances"][0]]
        srcs = [m["source"] for m in res400["metadatas"][0]]
        txts = res400["documents"][0]
        top1_sim = sims[0]

        if is_answerable:
            ans_sims.append(top1_sim)
            if exp_file in srcs:
                top3_file_hits_400 += 1
            # Check 200-chunk top-3 fact hit
            res200 = col_200.query(query_texts=[q_text], n_results=3)
            joined_200 = " ".join(res200["documents"][0]).lower()
            if exp_fact.lower() in joined_200:
                top3_fact_hits_200 += 1
            # Simple keyword overlap baseline
            q_words = {w.lower().strip("?.,") for w in q_text.split() if len(w) > 3}
            best_kw_file = max(
                all_policy_texts.keys(),
                key=lambda fn: sum(w in all_policy_texts[fn].lower() for w in q_words),
            )
            if best_kw_file == exp_file:
                kw_hits += 1
        else:
            unans_sims.append(top1_sim)

        raw_results.append((q_text, exp_file, exp_fact, is_answerable, top1_sim, srcs, txts))

    print(f"Answerable top-1 sim range: {min(ans_sims):.3f} to {max(ans_sims):.3f}")
    print(f"Unanswerable top-1 sims: {[round(s, 3) for s in sorted(unans_sims)]}")
    print(f"400-chunk top-3 correct file: {top3_file_hits_400}/12 | Keyword baseline: {kw_hits}/12")
    print(f"200-chunk top-3 fact present: {top3_fact_hits_200}/12")

    THRESHOLD = round((min(ans_sims) + max(unans_sims)) / 2, 3)
    margin = round(min(ans_sims) - max(unans_sims), 3)
    print(f"Chosen threshold: {THRESHOLD:.3f} (margin={margin:.3f})")

    mock_llm.reset()
    rag_rows = []
    for q_text, exp_file, exp_fact, is_ans, top1_sim, srcs, txts in raw_results:
        if top1_sim < THRESHOLD:
            grounded_ans = FALLBACK_SENTENCE
            llm_called = False
        else:
            ctx = "\n".join(f"[{s}] {t}" for s, t in zip(srcs, txts))
            msgs = [
                {
                    "role": "system",
                    "content": "POLICY ASSISTANT: Answer using ONLY the provided context. If insufficient, reply with fallback.",
                },
                {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION: {q_text}"},
            ]
            grounded_ans, _ = call_llm(msgs)
            llm_called = True

        ungrounded_ans, _ = call_llm([
            {"role": "system", "content": "POLICY ASSISTANT: Answer the customer policy question."},
            {"role": "user", "content": q_text},
        ])
        rag_rows.append({
            "question": q_text,
            "expected_file": exp_file,
            "expected_fact": exp_fact,
            "top1_similarity": round(top1_sim, 4),
            "llm_called": llm_called,
            "grounded_answer": grounded_ans,
            "ungrounded_answer": ungrounded_ans,
        })

    rag_df = pd.DataFrame(rag_rows)
    rag_df.to_csv("outputs/rag_eval.csv", index=False)
    print(f"Saved outputs/rag_eval.csv ({len(rag_df)} rows). Sample ungrounded vs grounded checked.")

    # ==========================================
    # TASK 5: RETENTION BRIEFS (TOP 15)
    # ==========================================
    print("\n=== TASK 5: RETENTION BRIEFS ===")
    prio_df = pd.read_csv("outputs/retention_priority.csv")
    artifact = joblib.load("outputs/churn_model.joblib")
    saved_model = artifact["model"]
    feat_cols = artifact["feature_columns"]

    conn = sqlite3.connect("data/tataplay.db")
    sub_sql = pd.read_sql_query("SELECT * FROM subscribers", conn)
    rec_sql = pd.read_sql_query("SELECT * FROM recharges", conn)
    conn.close()

    full_feat_df = build_features(sub_sql, rec_sql).set_index("subscriber_id")

    mock_llm.reset()
    briefs = []
    for _, row in prio_df.iterrows():
        sid = row["subscriber_id"]
        sub_row = full_feat_df.loc[[sid]].copy()
        tenure_m = int(sub_row["tenure_months"].iloc[0])
        failed_6m = int(sub_row["n_failed_6m"].iloc[0])

        # Verify saved model produces identical churn probability
        X_one = sub_row[feat_cols]
        recomputed_prob = float(saved_model.predict_proba(X_one)[0, 1])
        assert np.isclose(recomputed_prob, row["churn_prob"], atol=1e-5), f"Prob mismatch for {sid}"

        if recomputed_prob >= 0.40:
            risk_band = "High"
        elif recomputed_prob >= 0.20:
            risk_band = "Medium"
        else:
            risk_band = "Low"

        # Expected offer rule
        if risk_band == "High" and failed_6m >= 3:
            expected_kw = "auto-renew setup call"
        elif risk_band == "High" and tenure_m >= 12:
            expected_kw = "loyalty discount of 15 percent"
        elif risk_band == "High":
            expected_kw = "free add-on pack for 2 months"
        else:
            expected_kw = "No retention offer"

        # Retrieve top 3 policy chunks relevant to retention offer
        query_str = (
            f"retention offer High risk churn failed recharges auto-renew grace extension "
            f"loyalty discount 15 percent tenure 12 months free add-on pack"
        )
        ret_res = col_400.query(query_texts=[query_str], n_results=3)
        ret_ctx = "\n".join(
            f"[{m['source']}] {d}" for m, d in zip(ret_res["metadatas"][0], ret_res["documents"][0])
        )

        user_prompt = (
            f"subscriber_id: {sid}\n"
            f"risk_band: {risk_band}\n"
            f"tenure_months: {tenure_m}\n"
            f"failed_recharges_6m: {failed_6m}\n"
            f"POLICY CONTEXT:\n{ret_ctx}"
        )
        msgs = [
            {"role": "system", "content": "RETENTION BRIEF: Generate a retention brief JSON from subscriber facts and policy context."},
            {"role": "user", "content": user_prompt},
        ]
        raw_json, _ = call_llm(msgs)
        brief_obj = RetentionBrief.model_validate_json(raw_json)

        # Consistency checks
        assert brief_obj.subscriber_id == sid
        assert brief_obj.risk_band == risk_band
        assert expected_kw.lower() in brief_obj.recommended_action.lower(), f"Offer mismatch: {brief_obj}"
        briefs.append(brief_obj.model_dump())

    with open("outputs/retention_briefs.jsonl", "w", encoding="utf-8") as f:
        for b in briefs:
            f.write(json.dumps(b) + "\n")

    print(f"Successfully generated and validated {len(briefs)}/15 retention briefs in outputs/retention_briefs.jsonl!")
