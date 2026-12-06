import json
import os
import time
from typing import Literal
import pandas as pd
import requests
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError
import mock_llm

os.makedirs("outputs", exist_ok=True)
RATE_LIMIT_COUNT = 0

class LLMClientError(Exception):
    pass

def call_llm(
    messages: list[dict],
    model: str = "openai/gpt-4o-mini",
    max_tokens: int = 300,
    temperature: float = 0.0,
    headers: dict | None = None,
    url: str = mock_llm.URL,
) -> tuple[str, str]:
    global RATE_LIMIT_COUNT
    if headers is None:
        headers = {"Authorization": "Bearer mock-key", "Content-Type": "application/json"}

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    mode = os.getenv("LLM_MODE", "mock").lower()
    post_fn = requests.post if mode == "live" else mock_llm.post

    for attempt in range(4):
        resp = post_fn(url, headers=headers, json=payload, timeout=30)
        status = resp.status_code
        body = resp.json()

        if status == 200:
            choice = body["choices"][0]
            text = choice["message"]["content"]
            finish_reason = choice.get("finish_reason", "stop")
            if finish_reason == "length":
                print("NOTE: finish_reason is 'length' (truncated)")
            return text, finish_reason

        if status in (400, 401, 404):
            raise LLMClientError(f"HTTP {status}: {body}")

        if status == 429:
            RATE_LIMIT_COUNT += 1
            if attempt < 3:
                time.sleep(0.05 * (2 ** attempt))
                continue
            raise LLMClientError("HTTP 429: Max retries exceeded")

        raise LLMClientError(f"Unexpected HTTP {status}: {body}")

    raise LLMClientError("Failed after retries")

class TicketRecord(BaseModel):
    subscriber_id: str | None = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool

if __name__ == "__main__":
    # 1. Client Demonstrations
    print("=== TASK 1: CLIENT DEMONSTRATIONS ===")
    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hi"}], headers={})
    except LLMClientError as e:
        print("1) Missing header ->", e)

    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hi"}], url="https://openrouter.ai")
    except LLMClientError as e:
        print("2) Wrong URL ->", e)

    mock_llm.reset()
    txt, reason = call_llm([{"role": "user", "content": "Tell me about Tata Play"}], max_tokens=3)
    print(f"3) max_tokens=3 -> text={txt!r}, finish_reason={reason}")

    mock_llm.reset()
    call_llm([{"role": "user", "content": "My name is Kiran."}])
    mem_txt, _ = call_llm([{"role": "user", "content": "What is my name?"}])
    print("4) Memory test ->", mem_txt)

    mock_llm.reset()
    RATE_LIMIT_COUNT = 0
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    print(f"5) 30 calls -> rate_limits_recovered={RATE_LIMIT_COUNT}, total_calls={mock_llm._state['calls']}")

    # 2. Ticket Classification (146 readable tickets)
    print("\n=== TASK 2: TICKET CLASSIFICATION ===")
    tickets_df = pd.read_csv("data/raw/tickets.csv")
    few_shot_df = pd.read_csv("data/raw/few_shot_examples.csv")
    text_col = [c for c in tickets_df.columns if "text" in c or "ticket" in c or "desc" in c or "msg" in c or "body" in c][-1]
    label_col = [c for c in tickets_df.columns if "cat" in c or "label" in c][-1]

    readable = tickets_df[~tickets_df[text_col].astype(str).str.strip().isin(["", "...", "nan", "None"])].copy()
    print(f"Readable tickets: {len(readable)} of {len(tickets_df)}")

    weak_sys = "TICKET CLASSIFIER: Help categorize this customer message."
    zero_sys = (
        "TICKET CLASSIFIER: You are a Tata Play support classifier. "
        "Classify the ticket into one of: billing, signal, plan_change, cancellation. "
        "Reply with only the label."
    )
    fs_text_col = [c for c in few_shot_df.columns if "text" in c or "ticket" in c][-1]
    fs_lab_col = [c for c in few_shot_df.columns if "cat" in c or "label" in c][-1]
    examples_str = "\n".join(
        f"Ticket: {r[fs_text_col]}\nLabel: {r[fs_lab_col]}" for _, r in few_shot_df.iterrows()
    )
    few_sys = f"{zero_sys}\n\nExamples:\n{examples_str}"

    VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}
    results = {}
    for name, sys_prompt in [("weak", weak_sys), ("zero_shot", zero_sys), ("few_shot", few_sys)]:
        mock_llm.reset()
        RATE_LIMIT_COUNT = 0
        preds = []
        prompt_tmpl = ChatPromptTemplate.from_messages([("system", "{sys}"), ("user", "{ticket}")])
        for t in readable[text_col]:
            lc_msgs = prompt_tmpl.format_messages(sys=sys_prompt, ticket=str(t))
            msgs = [{"role": "system" if m.type == "system" else "user", "content": m.content} for m in lc_msgs]
            out, _ = call_llm(msgs)
            preds.append(out.strip())
        valid_cnt = sum(p in VALID_LABELS for p in preds)
        corr_cnt = sum(p == y for p, y in zip(preds, readable[label_col]))
        results[name] = preds
        print(f"{name:10s} -> valid={valid_cnt}/{len(readable)}, correct={corr_cnt} ({corr_cnt/len(readable)*100:.2f}%), 429_retries={RATE_LIMIT_COUNT}")

    out_cls = readable[["ticket_id", text_col, label_col]].copy()
    out_cls["weak_pred"] = results["weak"]
    out_cls["zero_shot_pred"] = results["zero_shot"]
    out_cls["few_shot_pred"] = results["few_shot"]
    out_cls.to_csv("outputs/ticket_classification.csv", index=False)

    # 3. Validated Extraction (150 tickets)
    print("\n=== TASK 3: VALIDATED EXTRACTION ===")
    for desc, sample in [
        ("Coercion ('3' -> 3)", {"subscriber_id": "TP00001", "category": "billing", "urgency": "3", "wants_refund": False}),
        ("Invalid urgency=9", {"subscriber_id": "TP00001", "category": "billing", "urgency": 9, "wants_refund": False}),
        ("Invalid category='refund'", {"subscriber_id": "TP00001", "category": "refund", "urgency": 2, "wants_refund": True}),
    ]:
        try:
            obj = TicketRecord.model_validate(sample)
            print(f"  {desc}: PASSED -> urgency={obj.urgency} (type={type(obj.urgency).__name__})")
        except ValidationError as ve:
            err = ve.errors()[0]
            print(f"  {desc}: FAILED -> field={err['loc'][0]}, type={err['type']}")

    mock_llm.reset()
    RATE_LIMIT_COUNT = 0
    first_ok, retry_ok, manual_cnt, first_fail = 0, 0, 0, 0
    ext_records = []

    for _, row in tickets_df.iterrows():
        tid = row["ticket_id"]
        t_text = str(row[text_col])
        msgs = [
            {"role": "system", "content": "TICKET EXTRACTOR: Extract subscriber_id, category, urgency (1-5), wants_refund as JSON."},
            {"role": "user", "content": t_text},
        ]
        parsed_obj = None
        for attempt in range(3):  # initial + up to 2 retries
            raw_out, _ = call_llm(msgs)
            try:
                data = json.loads(raw_out)
                parsed_obj = TicketRecord.model_validate(data)
                if attempt == 0:
                    first_ok += 1
                else:
                    retry_ok += 1
                break
            except (json.JSONDecodeError, ValidationError) as err:
                if attempt == 0:
                    first_fail += 1
                msgs.append({"role": "assistant", "content": raw_out})
                msgs.append({"role": "user", "content": f"VALIDATION ERROR: {err}"})

        if parsed_obj is not None:
            rec_dict = {"ticket_id": tid, "status": "ok", **parsed_obj.model_dump()}
        else:
            manual_cnt += 1
            rec_dict = {"ticket_id": tid, "status": "manual_review"}
        ext_records.append(rec_dict)

    with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as f:
        for r in ext_records:
            f.write(json.dumps(r) + "\n")

    print(
        f"Extraction summary -> first_time_valid={first_ok}, valid_after_retry={retry_ok}, "
        f"manual_review={manual_cnt} | first_attempt_failures={first_fail} | 429_retries={RATE_LIMIT_COUNT}"
    )
