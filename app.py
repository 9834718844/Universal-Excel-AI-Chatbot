import io
import json
import re
from typing import Any

import pandas as pd
import streamlit as st
import requests

st.set_page_config(page_title="Universal Excel AI", page_icon="📊", layout="wide")
st.title("📊 Universal Excel AI Chatbot")
st.caption("Upload Excel/CSV → AI analyzes the dataset → ask for updates, insights, or charts → preview and download.")

# Secrets are read from .streamlit/secrets.toml locally or Streamlit Cloud Settings → Secrets.
# Never hardcode an API token here or commit secrets.toml to GitHub.

# Cloudflare Workers AI settings. Add secrets in Streamlit Cloud or .streamlit/secrets.toml.
CLOUDFLARE_ACCOUNT_ID = st.secrets.get("CLOUDFLARE_ACCOUNT_ID", "")
CLOUDFLARE_API_TOKEN = st.secrets.get("CLOUDFLARE_API_TOKEN", "")
CLOUDFLARE_MODEL = st.secrets.get(
    "CLOUDFLARE_MODEL", "@cf/meta/llama-3.1-8b-instruct"
)
CLOUDFLARE_TIMEOUT = 120

def ask_cloudflare(prompt, profile):
    if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
        raise RuntimeError(
            "Cloudflare AI is not configured. Add CLOUDFLARE_ACCOUNT_ID and "
            "CLOUDFLARE_API_TOKEN to Streamlit Secrets."
        )

    system = f"""
You are an Excel data analyst and command planner. Dataset metadata:
{json.dumps(profile, default=str)}

Return ONLY valid JSON, no markdown, with keys:
intent: one of "edit", "insight", "chart", "unsupported"
summary: short plain-English result/request description
operation: one of "set_value", "increase_percent", "decrease_percent", "filter", "sort",
"add_column_formula", "drop_column", "rename_column", "remove_duplicates", "fill_missing",
"add_row", "none"
column: exact existing column name or null
value: scalar value or null
percent: number or null
filter_column: exact column or null
filter_operator: one of "equals", "contains", "greater_than", "less_than", "not_equals" or null
filter_value: scalar or null
sort_ascending: boolean or null
new_column: name or null
formula: one of "sum", "difference", "product", "ratio", "profit", "margin_percent" or null
formula_columns: list of exact column names
row_values: object with exact column names and values or null
chart_type: "bar", "line", "scatter", "histogram", "pie" or null
chart_x: exact column name or null
chart_y: exact numeric column name or null
insight_request: concise analysis question or null

Rules:
- Use only columns listed in metadata.
- Never invent data or column names.
- If prompt is unclear or asks a risky/destructive operation, choose unsupported and explain.
- For edits, use a clear operation and required fields. For profit/loss, use an existing profit/revenue/cost column if present; don't assume profit can be calculated without required fields.
- For a chart request, select suitable columns based on request and data types.
"""
    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{CLOUDFLARE_MODEL}"
    )
    headers = {
        "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json",
    }
    # Use the prompt format verified in the standalone Cloudflare API test.
    payload = {
        "prompt": system + "\n\nUSER COMMAND: " + prompt + "\nReturn exactly one JSON object only. Do not repeat it or add any text after it.",
        "temperature": 0,
        "max_tokens": 1200,
    }

    try:
        response = requests.post(
            url, headers=headers, json=payload, timeout=CLOUDFLARE_TIMEOUT
        )
        if response.status_code != 200:
            # Avoid displaying credentials; Cloudflare error body may contain diagnostics.
            raise RuntimeError(
                f"Cloudflare AI returned HTTP {response.status_code}. "
                "Check Account ID, token permissions, model name, and quota."
            )
        body = response.json()
        result = body.get("result", {})
        raw = result.get("response") or result.get("text")
        if not raw and isinstance(result.get("choices"), list):
            raw = result["choices"][0].get("message", {}).get("content")
        if not raw:
            raise RuntimeError("Cloudflare returned no text response. Check the model/API response.")
