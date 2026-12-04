import io
import json
import re

import pandas as pd
import streamlit as st
import requests

st.set_page_config(page_title="Universal Excel AI", page_icon="📊", layout="centered")
st.title("Universal Excel AI Chatbot")
st.caption("Upload a spreadsheet, ask naturally, and get a direct result.")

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
    raise ValueError("Upload .xlsx, .xls, or .csv.")


def profile_data(df):
    return {
        "row_count": int(len(df)),
        "column_names": [str(c) for c in df.columns],
        "data_types": {str(c): str(df[c].dtype) for c in df.columns},
        "numeric_columns": [str(c) for c in df.select_dtypes(include="number").columns],
        "missing_by_column": {str(c): int(n) for c, n in df.isna().sum().items()},
        "sample_records": df.head(3).astype(object).where(pd.notna(df.head(3)), None).to_dict("records"),
    }


def ask_ai(command, profile):
    if not ACCOUNT or not TOKEN:
        raise RuntimeError("Cloudflare AI credentials are missing. Add Account ID and API Token in Streamlit Secrets.")
    instructions = f"""
You are a careful universal spreadsheet analyst. Dataset profile:
{json.dumps(profile, default=str)}

Return exactly ONE valid JSON object and no markdown, prose, or duplicate objects.
Use this exact JSON shape (fill values; use null or [] when not applicable):
{{
  "action": "lookup",
  "summary": "Short plain-language result description",
  "filters": [],
  "select_columns": [],
  "operation": "none",
  "column": null,
  "value": null,
  "percent": null,
  "new_column": null,
  "formula": null,
  "formula_columns": [],
  "sort_ascending": true,
  "sort_column": null,
  "limit": null,
  "group_by": null,
  "aggregate_column": null,
  "aggregate": null,
  "chart_type": null,
  "chart_x": null,
  "chart_y": null
}}
Allowed action: lookup|edit|analysis|chart|unsupported
Allowed filters: array of {{column, operator, value}}, operator equals|contains|greater_than|less_than|not_equals
Allowed operation: set_value|increase_percent|decrease_percent|sort|remove_duplicates|fill_missing|add_column_formula|rename_column|drop_column|none
Allowed formula: sum|difference|product|ratio|profit|margin_percent
Allowed aggregate: sum|mean|count|min|max
Allowed chart: bar|line|scatter|histogram
Rules:
- Show/find/get/list/which/how many means lookup or analysis, NEVER edit.
- "how many" means count records after filters.
- For a person/product/student by ID, use a filter on the best matching ID-like column. If uncertain, don't guess.
- Select only requested columns. For "first name" or "salary", use the exact or closest available column.
- Updates need clear edit intent and a specific target. Do not change all rows unless explicitly requested.
- If a requested single record matches zero or multiple records, don't invent or silently choose.
- Use only exact columns from the profile. Unclear/destructive requests should be unsupported.
- For analysis, use group_by/aggregate when appropriate. For charts choose valid columns.
USER COMMAND: {command}
"""
    url = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/run/{MODEL}"
    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        json={"prompt": instructions, "temperature": 0, "max_tokens": 1400},
        timeout=TIMEOUT,
    )
    if response.status_code != 200:
