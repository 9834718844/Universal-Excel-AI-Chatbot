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

You are NOT a Python code generator. Never return Python code, functions, explanations, or markdown. Return exactly ONE valid JSON object and no text before or after it. If unsure, action must be "unsupported".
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
Allowed filters: array of {{column, operator, value}}, operator equals|contains|greater_than|less_than|greater_equal|less_equal|not_equals|starts_with|ends_with|is_empty|not_empty
Allowed operation: set_value|increase_percent|decrease_percent|sort|remove_duplicates|fill_missing|add_column_formula|rename_column|drop_column|none
Allowed formula: sum|difference|product|ratio|profit|margin_percent
Allowed aggregate: sum|mean|count|min|max
Allowed chart: bar|line|scatter|histogram
Natural-language understanding:
- Interpret the complete sentence, simple everyday wording, synonyms, spelling variations, and conversational phrasing. Do not require technical terms or fixed prompt templates.
- The uploaded file may describe employees, customers, products, students, inventory, finance, sales, or any other domain. Infer the context from its actual columns and sample records; never assume one fixed dataset type.
- Map everyday phrases: "go up/raise/make higher/add to" = increase; "bring down/reduce/lower/cut" = decrease; "same as/matches/equal" = equals; "more than/higher/above" = greater_than; "less than/lower/below" = less_than; "different from/not equal" = not_equals; "at least/no less than" = greater_equal; "at most/no more than" = less_equal.
- Understand arithmetic requests (add, subtract, multiply, divide, percentage increase/decrease, total, difference, average), relational requests (greater/less/equal/not equal/range comparisons), and logical requests (and, or, not) using available columns.
- "Compare A with B" means analysis, not an edit, unless the user explicitly asks to change data.
- Understand casual prompts such as "who earns more", "find cheaper ones", "how many are missing", "show top/bottom", "what changed", "give me the total", or "make these 10% higher" from dataset context.
- Return a valid plan matching the full intent. Never return code, markdown, or explanations instead of the JSON plan.
- Show/find/get/list/which/how many means lookup or analysis, NEVER edit.
- "how many" means count records after filters; summary/count requests should use analysis.
- For a person/product/student/customer/item by ID or name, use the best matching ID/name column. If ambiguous, avoid guessing.
- Select only requested columns. For first name, salary, price, quantity, marks, or date, match the closest real column using the profile.
- Updates need clear edit intent and a specific target. Do not change all rows unless explicitly requested. "All", "each", or "everyone" means all matching records only.
- If a requested single record matches zero or multiple records, don't invent or silently choose.
- Use only exact column names from the profile. Validate filter and formula columns against it.
- Use AND filters for multiple conditions unless the user clearly says OR; if OR cannot be represented safely, choose unsupported rather than silently changing meaning.
- For arithmetic analysis, calculate using actual data and choose group_by/aggregate when appropriate. For charts choose valid columns.
- If underspecified or potentially destructive, request clarification in the short summary; do not perform a guessed edit.
USER COMMAND: {command}
