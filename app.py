import io, json, re
import pandas as pd
import streamlit as st
import requests

st.set_page_config(page_title="Universal Excel AI", page_icon="📊", layout="centered")
st.title("Universal Excel AI Chatbot")
st.caption("Upload a dataset and ask naturally. The app profiles your data, then searches, analyzes, or prepares edits.")

ACCOUNT = st.secrets.get("CLOUDFLARE_ACCOUNT_ID", "")
TOKEN = st.secrets.get("CLOUDFLARE_API_TOKEN", "")
MODEL = st.secrets.get("CLOUDFLARE_MODEL", "@cf/meta/llama-3.1-8b-instruct")
TIMEOUT = 120

def read_upload(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith((".xlsx", ".xls")):
        xls = pd.ExcelFile(file)
        sheet = st.selectbox("Worksheet", xls.sheet_names) if len(xls.sheet_names) > 1 else xls.sheet_names[0]
        return pd.read_excel(xls, sheet_name=sheet)
    raise ValueError("Upload .xlsx, .xls, or .csv")

def profile_data(df):
    return {
        "row_count": int(len(df)), "column_names": [str(c) for c in df.columns],
        "data_types": {str(c): str(df[c].dtype) for c in df.columns},
        "numeric_columns": [str(c) for c in df.select_dtypes(include="number").columns],
        "missing_by_column": {str(c): int(n) for c, n in df.isna().sum().items()},
        "sample_records": df.head(3).astype(object).where(pd.notna(df.head(3)), None).to_dict("records")
    }

def ask_ai(command, profile):
    if not ACCOUNT or not TOKEN:
        raise RuntimeError("Cloudflare AI credentials are missing. Add Account ID and API Token in Streamlit Secrets.")
    instructions = f"""
You are an accurate universal spreadsheet analyst. Use the dataset profile below and interpret the user's natural-language command.
PROFILE: {json.dumps(profile, default=str)}
Return ONE valid JSON object only, no markdown, with these keys:
action: "lookup" | "edit" | "analysis" | "chart" | "unsupported"
summary: concise result description
filters: array of objects {{ "column": exact column name, "operator": "equals|contains|greater_than|less_than|not_equals", "value": scalar }}
select_columns: array of exact columns or []
operation: "set_value|increase_percent|decrease_percent|sort|remove_duplicates|fill_missing|add_column_formula|rename_column|drop_column|none"
column: exact column name or null
value: scalar or null
percent: number or null
new_column: string or null
formula: "sum|difference|product|ratio|profit|margin_percent" or null
formula_columns: exact column names list or []
sort_ascending: true/false/null
sort_column: exact column or null
limit: integer or null
group_by: exact column or null
aggregate_column: exact numeric column or null
aggregate: "sum|mean|count|min|max" or null
chart_type: "bar|line|scatter|histogram" or null
chart_x: exact column or null
chart_y: exact numeric column or null
Rules:
- "show/find/get/list/which/how many" means lookup or analysis, NEVER edit.
- If user asks for one row/employee/product/student by ID, use a filter on the matching ID-like column; use available names/columns only.
- "first name" or "salary" selects that exact or closest matching column based on listed columns; select only requested columns.
- "how many" is analysis with count, optionally filtered.
- Updates require clear edit intent. Use filters to target rows; if target is ambiguous, do not edit and explain in summary.
- Never invent column names, values, or filters. For an unclear command use unsupported.
- For analysis use group_by/aggregate when appropriate; otherwise leave them null and summarize request.
- For edit commands, do not apply a broad change unless user explicitly requests all rows.
USER COMMAND: {command}
"""
    url = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/run/{MODEL}"
    response = requests.post(url, headers={"Authorization": f"Bearer {TOKEN}", "Content-Type":"application/json"},
        json={"prompt": instructions, "temperature":0, "max_tokens":1400}, timeout=TIMEOUT)
    if response.status_code != 200:
        raise RuntimeError(f"Cloudflare API error HTTP {response.status_code}. Check credentials, model permissions, or quota.")
    body = response.json()
    result = body.get("result") or {}
    raw = result.get("response") or result.get("text")
    if not raw and result.get("choices"):
        raw = result["choices"][0].get("message", {}).get("content")
    if not raw:
        raise RuntimeError("AI provider returned an empty response. Try again or check the model/API.")
    raw = str(raw).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
    start = raw.find("{")
    if start < 0:
        raise RuntimeError("AI response did not contain a JSON object.")
    try:
        plan, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError as e:
        raise RuntimeError(f"AI returned malformed JSON ({e.msg}). Please retry.")
    if not isinstance(plan, dict):
        raise RuntimeError("AI response was not a JSON object.")
    return plan
