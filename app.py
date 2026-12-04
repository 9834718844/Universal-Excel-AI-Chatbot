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

# Cloudflare Workers AI settings. Add secrets in Streamlit Cloud or .streamlit/secrets.toml.
CLOUDFLARE_ACCOUNT_ID = st.secrets.get("CLOUDFLARE_ACCOUNT_ID", "e9d9844c0dd2386cdf699ba0e28cf831")
CLOUDFLARE_API_TOKEN = st.secrets.get("CLOUDFLARE_API_TOKEN", "cfut_imezLyrP3vVLxR5m703JWaL5bfTEE85zqa12bvgD3becc87d")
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
    payload = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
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
        raw = str(raw).strip()
        raw = re.sub(r"^```(?:json)?\\s*|\\s*```$", "", raw, flags=re.MULTILINE).strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Some models wrap JSON with a brief preface; extract the first JSON object.
            start, end = raw.find("{"), raw.rfind("}")
            if start >= 0 and end > start:
                return json.loads(raw[start:end + 1])
            raise RuntimeError("AI response was not valid JSON. Try a clearer command.")

    except requests.Timeout:
        raise RuntimeError("Cloudflare AI timed out. Try again or use a shorter command.")
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not connect to Cloudflare AI: {exc}")

def load_file(upload):
    ext = upload.name.lower()
    if ext.endswith(".csv"):
        return pd.read_csv(upload)
    if ext.endswith(".xlsx") or ext.endswith(".xls"):
        xls = pd.ExcelFile(upload)
        sheet = st.selectbox("Select worksheet", xls.sheet_names)
        return pd.read_excel(xls, sheet_name=sheet)
    raise ValueError("Upload an Excel (.xlsx/.xls) or CSV file.")

def dataset_profile(df):
    numeric = list(df.select_dtypes(include="number").columns)
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    categorical = [c for c in df.columns if c not in numeric and c not in dates]
    sample = df.head(5).replace({pd.NA: None}).to_dict(orient="records")
    return {
        "rows": int(len(df)),
        "columns": list(map(str, df.columns)),
        "numeric_columns": numeric,
        "date_columns": dates,
        "categorical_columns": categorical,
        "missing_values": {str(k): int(v) for k, v in df.isna().sum().items()},
        "sample_rows": sample,
        "summary": df.describe(include="all").to_string()
    }

def ask_ollama(prompt, profile):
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
    response = get_ollama_client().chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ],
        options={"temperature": 0}
    )
    raw = response["message"]["content"].strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)

def execute_plan(df, plan):
    out = df.copy()
    op = plan.get("operation")
    col = plan.get("column")
    val = plan.get("value")
    changed = 0

    if op == "set_value":
        if col not in out.columns: raise ValueError("Column not found.")
        mask = pd.Series(True, index=out.index)
        fc = plan.get("filter_column")
        if fc and fc in out.columns:
            mask = out[fc].astype(str).str.contains(str(plan.get("filter_value", "")), case=False, na=False)
        out.loc[mask, col] = val
        changed = int(mask.sum())
    elif op in ("increase_percent", "decrease_percent"):
        if col not in out.columns: raise ValueError("Column not found.")
        out[col] = pd.to_numeric(out[col], errors="coerce")
        pct = float(plan.get("percent") or 0) / 100
        out[col] = out[col] * (1 + pct if op == "increase_percent" else 1 - pct)
        changed = int(out[col].notna().sum())
    elif op == "filter":
        fc = plan.get("filter_column") or col
        if fc not in out.columns: raise ValueError("Filter column not found.")
        fv = plan.get("filter_value")
        operator = plan.get("filter_operator", "equals")
        s = out[fc]
        if operator == "equals": mask = s.astype(str).str.lower() == str(fv).lower()
        elif operator == "not_equals": mask = s.astype(str).str.lower() != str(fv).lower()
        elif operator == "contains": mask = s.astype(str).str.contains(str(fv), case=False, na=False)
        elif operator == "greater_than": mask = pd.to_numeric(s, errors="coerce") > float(fv)
        elif operator == "less_than": mask = pd.to_numeric(s, errors="coerce") < float(fv)
        else: raise ValueError("Unsupported filter operator.")
        out = out[mask]
        changed = len(df) - len(out)
    elif op == "sort":
        if col not in out.columns: raise ValueError("Sort column not found.")
        out = out.sort_values(col, ascending=bool(plan.get("sort_ascending", True)))
        changed = len(out)
    elif op == "drop_column":
        if col not in out.columns: raise ValueError("Column not found.")
        out = out.drop(columns=[col]); changed = len(df)
    elif op == "rename_column":
        new_name = plan.get("new_column")
        if col not in out.columns or not new_name: raise ValueError("Column/name missing.")
        out = out.rename(columns={col: str(new_name)}); changed = len(out)
    elif op == "remove_duplicates":
        before = len(out); out = out.drop_duplicates(); changed = before - len(out)
    elif op == "fill_missing":
        if col not in out.columns: raise ValueError("Column not found.")
        out[col] = out[col].fillna(val); changed = int(df[col].isna().sum())
    elif op == "add_column_formula":
        name = plan.get("new_column")
        cols = plan.get("formula_columns") or []
        if not name or any(c not in out.columns for c in cols): raise ValueError("Formula column or source columns missing.")
        nums = [pd.to_numeric(out[c], errors="coerce") for c in cols]
        formula = plan.get("formula")
        if formula == "sum" and len(nums) >= 2: out[name] = nums[0] + nums[1]
        elif formula == "difference" and len(nums) >= 2: out[name] = nums[0] - nums[1]
        elif formula == "product" and len(nums) >= 2: out[name] = nums[0] * nums[1]
        elif formula == "ratio" and len(nums) >= 2: out[name] = nums[0] / nums[1].replace(0, pd.NA)
        elif formula == "profit" and len(nums) >= 2: out[name] = nums[0] - nums[1]
        elif formula == "margin_percent" and len(nums) >= 2: out[name] = (nums[0] - nums[1]) / nums[0].replace(0, pd.NA) * 100
        else: raise ValueError("Unsupported formula or insufficient columns.")
        changed = len(out)
    elif op == "add_row":
        row = plan.get("row_values") or {}
        out = pd.concat([out, pd.DataFrame([row])], ignore_index=True)
        changed = 1
    else:
        raise ValueError("This command isn't a supported Excel edit. Try a more specific prompt.")
    return out, changed

def make_excel(df, filename):
    output = io.BytesIO()
    if filename.lower().endswith(".csv"):
        df.to_csv(output, index=False)
        mime = "text/csv"
        name = "updated_data.csv"
    else:
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Updated Data")
        mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        name = "updated_data.xlsx"
    return output.getvalue(), mime, name

upload = st.file_uploader("Upload any Excel or CSV dataset", type=["xlsx", "xls", "csv"])
if upload:
    try:
        if "uploaded_signature" not in st.session_state or st.session_state.uploaded_signature != f"{upload.name}:{upload.size}":
            df = load_file(upload)
            st.session_state.df = df
            st.session_state.original_df = df.copy()
            st.session_state.uploaded_signature = f"{upload.name}:{upload.size}"
            st.session_state.profile = dataset_profile(df)
            st.session_state.pending_df = None
        df = st.session_state.df
        profile = st.session_state.profile

        st.success(f"Detected dataset: {len(df):,} rows × {len(df.columns)} columns")
        st.subheader("Automatic data profile")
        st.write("**Columns:**", ", ".join(map(str, df.columns)))
        st.write("**Numeric fields:**", ", ".join(profile["numeric_columns"]) or "None")
        st.write("**Likely dataset type:**")
        try:
            classification = ask_cloudflare("Identify the dataset category (employee, student, sales/product, finance, inventory, or other). Explain briefly.", profile)
            st.info(classification.get("summary", "Dataset analyzed."))
        except Exception:
            st.info("Dataset profile generated. Cloudflare AI category detection could not be completed; check your Secrets and connection.")
        with st.expander("View uploaded data"):
            st.dataframe(df.head(100), use_container_width=True)

        st.subheader("Ask for an update, insight, or dashboard")
        prompt = st.text_input("Your command", placeholder="Increase product price by 5%, show top 10 products by profit, or create a sales dashboard")
        if st.button("Run AI command", type="primary"):
            try:
                plan = ask_cloudflare(prompt, profile)
                st.session_state.last_plan = plan
                if plan.get("intent") == "edit" and plan.get("operation") not in ("none", None):
                    new_df, count = execute_plan(df, plan)
                    st.session_state.pending_df = new_df
                    st.session_state.pending_message = f"{plan.get('summary','Update prepared')}. Affected rows/records: {count:,}."
                    st.session_state.pending_count = count
                elif plan.get("intent") == "chart":
                    st.session_state.chart_plan = plan
                elif plan.get("intent") == "insight":
                    st.session_state.insight_plan = plan
                else:
                    st.warning(plan.get("summary", "Please make the command more specific."))
            except Exception as e:
                st.error(f"AI command failed: {e}")

        if st.session_state.get("pending_df") is not None:
            st.success(st.session_state.get("pending_message", "Preview ready"))
            st.subheader("Preview of proposed result")
            st.dataframe(st.session_state.pending_df.head(100), use_container_width=True)
            if st.button("Apply update to current session", type="primary"):
                st.session_state.df = st.session_state.pending_df.copy()
                st.session_state.pending_df = None
                st.success("Update applied to the in-app dataset. Download the updated file below.")
                st.rerun()

        if st.session_state.get("insight_plan"):
            st.subheader("Data insight")
            question = st.session_state.insight_plan.get("insight_request") or prompt
            st.write(f"Requested analysis: {question}")
            st.dataframe(df.describe(include="all").transpose(), use_container_width=True)
            numeric = df.select_dtypes(include="number")
            if not numeric.empty:
                st.write("Numeric data overview")
                st.bar_chart(numeric.mean(numeric_only=True))
            st.session_state.insight_plan = None

        if st.session_state.get("chart_plan"):
            cp = st.session_state.chart_plan
            x, y = cp.get("chart_x"), cp.get("chart_y")
            st.subheader("Dashboard / visualization")
            if x in df.columns and y in df.columns:
                chart_df = df[[x, y]].copy()
                chart_df[y] = pd.to_numeric(chart_df[y], errors="coerce")
                chart_df = chart_df.dropna()
                if cp.get("chart_type") == "scatter":
                    st.scatter_chart(chart_df, x=x, y=y)
                elif cp.get("chart_type") == "line":
                    st.line_chart(chart_df.set_index(x)[y])
                else:
                    st.bar_chart(chart_df.set_index(x)[y])
            elif y in df.columns:
                st.histogram if False else st.bar_chart(pd.to_numeric(df[y], errors="coerce").dropna())
            else:
                st.warning("AI couldn't choose valid chart columns. Ask for a chart and name the columns.")
            st.session_state.chart_plan = None

        st.subheader("Download your current data")
        data, mime, name = make_excel(st.session_state.df, upload.name)
        st.download_button("Download updated Excel/CSV", data=data, file_name=name, mime=mime)
    except Exception as e:
        st.error(f"File/data error: {e}")

st.sidebar.markdown("### Cloud AI status")
st.sidebar.caption(f"Provider: Cloudflare Workers AI")
st.sidebar.caption(f"Model: {CLOUDFLARE_MODEL}")
st.sidebar.caption("AI inference runs on Cloudflare; this app does not require Ollama running locally.")
st.sidebar.markdown("### Example commands")
st.sidebar.code("Classify this dataset\\nShow missing values\\nIncrease salary by 10%\\nFilter department = Sales\\nAdd profit = revenue - cost\\nShow top products by profit\\nCreate a bar chart of sales by region")
