import io
import json
import re
import zipfile
from datetime import datetime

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
    # Fast, header-first profiling: inspect column labels, types, representative
    # values, uniqueness, missingness, and numeric/date ranges without sending
    # the entire workbook to the AI model.
    columns_profile = {}
    normalized_headers = {}
    for col in df.columns:
        name = str(col)
        series = df[col]
        normalized_headers[name] = re.sub(r"[^a-z0-9]+", " ", name.casefold()).strip()
        examples = series.dropna().astype(str).drop_duplicates().head(6).tolist()
        info = {
            "actual_header": name,
            "normalized_header": normalized_headers[name],
            "dtype": str(series.dtype),
            "non_null_count": int(series.notna().sum()),
            "missing_count": int(series.isna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
            "example_values": examples,
        }
        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric.empty:
                info["numeric_min"] = float(numeric.min())
                info["numeric_max"] = float(numeric.max())
                info["numeric_mean"] = float(numeric.mean())
        if pd.api.types.is_datetime64_any_dtype(series):
            dates = series.dropna()
            if not dates.empty:
                info["date_min"] = str(dates.min())
                info["date_max"] = str(dates.max())
        columns_profile[name] = info

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "column_names": [str(c) for c in df.columns],
        "headers_exact_in_order": [str(c) for c in df.columns],
        "header_analysis": {
            "headers_as_uploaded": [str(c) for c in df.columns],
            "normalized_headers": normalized_headers,
            "first_data_row": df.head(1).astype(object).where(pd.notna(df.head(1)), None).to_dict("records"),
        },
        "columns_profile": columns_profile,
        "data_types": {str(c): str(df[c].dtype) for c in df.columns},
        "numeric_columns": [str(c) for c in df.select_dtypes(include="number").columns],
        "missing_by_column": {str(c): int(n) for c, n in df.isna().sum().items()},
        "sample_records": df.head(3).astype(object).where(pd.notna(df.head(3)), None).to_dict("records"),
    }


def ask_ai(command, profile):
    if not ACCOUNT or not TOKEN:
        raise RuntimeError("Cloudflare AI credentials are missing. Add Account ID and API Token in Streamlit Secrets.")
    instructions = """
You are a careful universal spreadsheet analyst. Dataset profile:
PROFILE_PLACEHOLDER

You are NOT a Python code generator. Never return Python code, functions, explanations, or markdown. Return exactly ONE valid JSON object and no text before or after it. If unsure about a specific field/value/target, do not guess that part; return a short clarification summary. Do not label a clearly interpretable request "unsupported" merely because it contains multiple clauses.
Use this exact JSON shape (fill values; use null or [] when not applicable):
{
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
  "chart_y": null,
  "steps": [],
  "row_values": {},
  "new_column_value": null
}
For a request containing multiple operations, use "steps" as an ordered list. Include every distinct requested change, no matter how many. Before returning, compare the plan against the original command clause by clause and make sure none is omitted. Each step is an object with:
"operation", "column", "value", "percent", "filters", "summary", "new_column", "formula", "formula_columns", "new_column_value", "row_values".
If user explicitly asks to add a column, use operation "add_column", exact requested header in new_column, and value in new_column_value (null if blank column requested).
If user explicitly asks to add a row/record, use operation "add_row" and row_values as a mapping of exact existing headers to values.
If user explicitly asks for a calculated/formula column, use "add_column_formula", new_column, formula, and formula_columns. Never invent a formula or add a row/column unless the user explicitly asks.
Each step must identify its own target rows and field. If one step is a lookup/analysis, use action "analysis" and do not mix data edits into it.
Allowed action: lookup|edit|analysis|chart|add_column|add_row|unsupported
Allowed filters: array of {column, operator, value}, operator equals|contains|greater_than|less_than|greater_equal|less_equal|not_equals|starts_with|ends_with|is_empty|not_empty
Allowed operation: set_value|increase_percent|decrease_percent|increase_amount|decrease_amount|multiply|divide|sort|remove_duplicates|fill_missing|add_column_formula|add_column|add_row|rename_column|drop_column|none
Allowed formula: sum|difference|product|ratio|profit|margin_percent
Allowed aggregate: sum|mean|count|min|max
Allowed chart: bar|line|scatter|histogram
Natural-language understanding:
- Interpret the complete sentence, simple everyday wording, synonyms, spelling variations, and conversational phrasing. Do not require technical terms or fixed prompt templates.
- Analyze the entire user command word by word and clause by clause before choosing an action. Preserve every requested condition, field, calculation, and change; do not silently ignore later clauses.
- A single command may contain several independent operations or several field updates. Plan for ALL requested steps in their original meaning and order. Use the "steps" array for multiple edits; each step must include its own exact column, value/amount, and row filter. Never execute only the first clause.
- For multi-field edits, extract every field/value pair, including phrases connected by "and", "also", "with", commas, or simple wording such as "name Rohan, age 42". Validate all targets and values before applying any changes; apply all or none.
- Understand commands phrased as goals, not formal instructions: "salary 10% higher", "make employee 1 age 42", "employee 1 should be Rohan", "put Sales for department", "take 500 off price", and similar everyday expressions.
- Distinguish SET from INCREASE/DECREASE: "salary to 50000" sets a value; "salary by 5000" or "salary 10% higher" changes the current value; "salary 5000 less" decreases it. Never treat an increment as a replacement value.
- Never claim all requested operations were completed unless each one was parsed, validated, and executed.
- FIRST inspect the uploaded file's exact header row/column names and sample first data row. Treat the headers as the schema for all field and ID matching. Normalize spaces, underscores, prefixes, abbreviations, and common units/currency suffixes where safe (e.g. Selling_Price_INR maps to "selling price").
- The uploaded file may describe employees, customers, products, students, inventory, finance, sales, parts, orders, or any other domain. Infer the context from its actual headers and sample records; never assume one fixed dataset type.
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
USER COMMAND: COMMAND_PLACEHOLDER
"""
    instructions = instructions.replace(
        "PROFILE_PLACEHOLDER", json.dumps(profile, default=str)
    ).replace("COMMAND_PLACEHOLDER", command)

    url = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/run/{MODEL}"
    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Content-Type": "application/json",
        },
        json={"prompt": instructions, "temperature": 0, "max_tokens": 1400},
        timeout=TIMEOUT,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Cloudflare API error HTTP {response.status_code}. "
            "Check credentials, model permissions, or quota."
        )
    body = response.json()
    result = body.get("result") or {}
    raw = result.get("response") or result.get("text")
    if not raw and result.get("choices"):
        raw = result["choices"][0].get("message", {}).get("content")
    if not raw:
        raise RuntimeError("AI provider returned an empty response. Check model/API response.")
    raw = str(raw).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < start:
        raise RuntimeError("AI response did not contain a complete JSON object. Please retry.")
    decoder = json.JSONDecoder()
    plan = None
    parse_error = None
    # Try every opening brace; models sometimes prepend explanations or emit partial JSON.
    for pos in (m.start() for m in re.finditer(r"\{", raw)):
        try:
            candidate_plan, _ = decoder.raw_decode(raw[pos:])
            if isinstance(candidate_plan, dict):
                plan = candidate_plan
                break
        except json.JSONDecodeError as exc:
            parse_error = exc
    if plan is None:
        preview = raw[:240].replace("\\n", " ")
        detail = parse_error.msg if parse_error else "no JSON object found"
        raise RuntimeError(f"AI response could not be parsed ({detail}). Response preview: {preview}")
    if not isinstance(plan, dict):
        raise RuntimeError("AI response was not a JSON object.")
    if plan.get("action") not in {"lookup", "edit", "analysis", "chart", "add_column", "add_row", "unsupported"}:
        raise RuntimeError("AI returned an unknown action. Please rephrase the command.")
    plan.setdefault("filters", [])
    plan.setdefault("select_columns", [])
    plan.setdefault("operation", "none")
    plan.setdefault("summary", "Completed request")
    return plan


def apply_filters(df, filters):
    result = df.copy()
    for item in filters or []:
        col = item.get("column")
        op = item.get("operator", "equals")
        val = item.get("value")
        if col not in result.columns:
            raise ValueError(f"AI selected an unknown filter column: {col}")
        if val is None:
            raise ValueError(f"Filter value is missing for column: {col}")
        s = result[col]
        if op == "equals":
            mask = s.astype(str).str.strip().str.casefold() == str(val).strip().casefold()
        elif op == "not_equals":
            mask = s.astype(str).str.strip().str.casefold() != str(val).strip().casefold()
        elif op == "contains":
            mask = s.astype(str).str.contains(str(val), case=False, na=False, regex=False)
        elif op == "greater_than":
            mask = pd.to_numeric(s, errors="coerce") > float(val)
        elif op == "less_than":
            mask = pd.to_numeric(s, errors="coerce") < float(val)
        elif op == "greater_equal":
            mask = pd.to_numeric(s, errors="coerce") >= float(val)
        elif op == "less_equal":
            mask = pd.to_numeric(s, errors="coerce") <= float(val)
        elif op == "starts_with":
            mask = s.astype(str).str.startswith(str(val), na=False)
        elif op == "ends_with":
            mask = s.astype(str).str.endswith(str(val), na=False)
        elif op == "is_empty":
            mask = s.isna() | s.astype(str).str.strip().eq("")
        elif op == "not_empty":
            mask = ~(s.isna() | s.astype(str).str.strip().eq(""))
        else:
            raise ValueError(f"Unsupported filter operator: {op}")
        result = result[mask]
    return result


def auto_resolve_edit_target(df, plan, command):
    """Infer a missing record filter only when the user ID maps uniquely to one real row."""
    if plan.get("action") != "edit" or plan.get("filters"):
        return plan
    if plan.get("operation") not in {"set_value", "increase_percent", "decrease_percent", "increase_amount", "decrease_amount", "multiply", "divide", "fill_missing"}:
        return plan

    text = command.casefold()
    # Generic noun + identifier, supporting product/employee/order/part/etc.
    match = re.search(
        r"\b(?:update|change|set|edit|modify|increase|decrease|raise|lower|make)\s+([a-z][a-z0-9_-]{1,25})\s+(?:(?:id|number|no\.?|code)\s*)?#?\s*([a-z0-9][a-z0-9_-]*)\b",
        text,
    )
    if not match:
        match = re.search(
            r"\b([a-z][a-z0-9_-]{1,25})\s+(?:(?:id|number|no\.?|code)\s*)?#?\s*([a-z0-9][a-z0-9_-]*)\b",
            text,
        )
    if not match:
        return plan
    entity = re.sub(
        r"\b(update|change|set|edit|modify|increase|decrease|raise|lower|make|the|a|an|to)\b",
        " ", match.group(1)
    )
    entity = re.sub(r"[^a-z0-9]+", " ", entity).strip()
    requested_id = match.group(2).strip()

    id_columns = [
        c for c in df.columns
        if re.search(r"(?:^|[_\s-])(id|code|number|no)(?:$|[_\s-])", str(c).casefold())
        or str(c).casefold().endswith(("id", "_code", "code_no", "number"))
    ]
    if not id_columns:
        return plan

    entity_words = [w for w in entity.split() if len(w) > 2]
    scored = []
    for col in id_columns:
        normalized = re.sub(r"[^a-z0-9]+", " ", str(col).casefold()).strip()
        score = sum(word in normalized for word in entity_words)
        if normalized in {"id", "code", "number"}:
            score += 0.1
        scored.append((score, col))
    best_score = max(score for score, _ in scored)
    best = [col for score, col in scored if score == best_score]
    if len(best) != 1:
        if len(id_columns) == 1:
            best = id_columns
        else:
            return plan
    id_col = best[0]

    normalized_values = df[id_col].astype(str).str.strip().str.casefold()
    matches = df[normalized_values == requested_id.casefold()]
    if matches.empty:
        numeric_id = pd.to_numeric(pd.Series([requested_id]), errors="coerce").iloc[0]
        if pd.notna(numeric_id):
            matches = df[pd.to_numeric(df[id_col], errors="coerce") == numeric_id]
    if len(matches) != 1:
        return plan

    fixed = dict(plan)
    fixed["filters"] = [{"column": str(id_col), "operator": "equals", "value": matches.iloc[0][id_col]}]
    return fixed


def validate_plan_columns(df, plan):
    """Check AI-selected columns against the actual workbook before running."""
    actual = set(df.columns)
    for item in plan.get("filters") or []:
        if not isinstance(item, dict) or item.get("column") not in actual:
            raise ValueError("A planned filter does not match an actual column.")
    for key in ("column", "sort_column", "group_by", "aggregate_column", "chart_x", "chart_y"):
        col = plan.get(key)
        if col is not None and col not in actual:
            raise ValueError(f"Planned {key.replace('_', ' ')} is not an actual dataset column.")
    for key in ("select_columns", "formula_columns"):
        cols = plan.get(key) or []
        if any(col not in actual for col in cols):
            raise ValueError(f"Planned {key.replace('_', ' ')} contains an unknown dataset column.")
    for step in plan.get("steps") or []:
        validate_plan_columns(df, step)
    row_values = plan.get("row_values") or {}
    if isinstance(row_values, dict) and any(k not in actual for k in row_values):
        raise ValueError("A new row references a header that does not exist in this dataset.")
    return plan


def execute_edit(df, plan):
    # Execute every planned edit step against a working copy. If any step fails,
    # the original dataset remains unchanged; the caller receives no partial edit.
    steps = plan.get("steps")
    if isinstance(steps, list) and steps:
        working = df.copy()
        total_changed = 0
        logs = []
        for step in steps:
            if not isinstance(step, dict):
                raise ValueError("The AI plan contained an invalid operation step.")
            step_plan = dict(plan)
            step_plan.update(step)
            step_plan.pop("steps", None)
            working, changed, detail = execute_edit(working, step_plan)
            total_changed += changed
            if detail is not None and not detail.empty:
                logs.append(detail)
        combined = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame()
        return working, total_changed, combined
    out = df.copy()
    filters = plan.get("filters") or []
    target = apply_filters(out, filters)
    op = plan.get("operation")
    col = plan.get("column")
    value = plan.get("value")
    if op in ("set_value", "increase_percent", "decrease_percent", "increase_amount", "decrease_amount", "multiply", "divide", "fill_missing") and col not in out.columns:
        raise ValueError(f"Column not found: {col}")

    # For targeted edits, require at least one match and avoid accidental whole-sheet edits.
    if op in ("set_value", "increase_percent", "decrease_percent", "increase_amount", "decrease_amount", "multiply", "divide", "fill_missing") and filters and target.empty:
        raise ValueError("No rows matched your update condition. Nothing changed.")
    if op in ("set_value", "increase_percent", "decrease_percent", "increase_amount", "decrease_amount", "multiply", "divide") and not filters:
        if len(out) > 1:
            raise ValueError("No row filter was provided. To avoid changing every row by mistake, specify which record(s) to update.")
        target = out

    changed_count = 0
    before_after = None

    if op == "set_value":
        idx = target.index
        before_after = pd.DataFrame({"Row": idx, "Column": col, "Old value": out.loc[idx, col].astype(str), "New value": value})
        out.loc[idx, col] = value
        changed_count = len(idx)
    elif op in ("increase_percent", "decrease_percent", "increase_amount", "decrease_amount", "multiply", "divide"):
        idx = target.index
        old = pd.to_numeric(out.loc[idx, col], errors="coerce")
        amount = float(plan.get("value") if op in ("increase_amount", "decrease_amount", "multiply", "divide") else plan.get("percent") or 0)
        if op in ("increase_percent", "decrease_percent"):
            factor = 1 + amount / 100 if op == "increase_percent" else 1 - amount / 100
            new = old * factor
        elif op == "increase_amount":
            new = old + amount
        elif op == "decrease_amount":
            new = old - amount
        elif op == "multiply":
            new = old * amount
        else:
            if amount == 0:
                raise ValueError("Division by zero was blocked. No changes were made.")
            new = old / amount
        if old.isna().any():
            raise ValueError("The target column contains nonnumeric/missing values. No partial update was applied.")
        before_after = pd.DataFrame({"Row": idx, "Column": col, "Old value": old, "New value": new})
        out.loc[idx, col] = new
        changed_count = int(old.notna().sum())
    elif op == "fill_missing":
        idx = target.index
        missing_idx = idx[out.loc[idx, col].isna()]
        before_after = pd.DataFrame({"Row": missing_idx, "Column": col, "Old value": "<missing>", "New value": value})
        out.loc[missing_idx, col] = value
        changed_count = len(missing_idx)
    elif op == "sort":
        sort_col = plan.get("sort_column") or col
        if sort_col not in out.columns:
            raise ValueError(f"Sort column not found: {sort_col}")
        out = out.sort_values(sort_col, ascending=bool(plan.get("sort_ascending", True)))
        changed_count = len(out)
    elif op == "remove_duplicates":
        old_len = len(out)
        out = out.drop_duplicates()
        changed_count = old_len - len(out)
    elif op == "rename_column":
        new_name = plan.get("new_column")
        if col not in out.columns or not new_name:
            raise ValueError("Provide an existing column and a new column name.")
        if new_name in out.columns:
            raise ValueError(f"Column already exists: {new_name}")
        out = out.rename(columns={col: str(new_name)})
        changed_count = len(out)
    elif op == "drop_column":
        if col not in out.columns:
            raise ValueError(f"Column not found: {col}")
        out = out.drop(columns=[col])
        changed_count = len(out)
    elif op == "add_column_formula":
        name = plan.get("new_column")
        cols = plan.get("formula_columns") or []
        if not name or len(cols) < 2 or any(c not in out.columns for c in cols[:2]):
            raise ValueError("Formula needs a new column name and two existing source columns.")
        a, b = [pd.to_numeric(out[c], errors="coerce") for c in cols[:2]]
        formula = plan.get("formula")
        if formula in ("sum", "profit"): out[name] = a - b if formula == "profit" else a + b
        elif formula == "difference": out[name] = a - b
        elif formula == "product": out[name] = a * b
        elif formula == "ratio": out[name] = a / b.replace(0, pd.NA)
        elif formula == "margin_percent": out[name] = (a - b) / a.replace(0, pd.NA) * 100
        else: raise ValueError("Unsupported formula.")
        changed_count = len(out)
    elif op == "add_column":
        name = plan.get("new_column")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A new column header is required.")
        name = name.strip()
        if name in out.columns:
            raise ValueError(f"Column already exists: {name}")
        fill_value = plan.get("new_column_value")
        out[name] = fill_value
        changed_count = len(out)
        before_after = pd.DataFrame([{
            "Row": "all", "Column": name, "Old value": "<column absent>",
            "New value": "<blank>" if fill_value is None else str(fill_value)
        }])
    elif op == "add_row":
        row_values = plan.get("row_values") or {}
        if not isinstance(row_values, dict):
            raise ValueError("New row values must be a header-to-value mapping.")
        unknown = [key for key in row_values if key not in out.columns]
        if unknown:
            raise ValueError(f"New row contains unknown headers: {unknown}")
        new_row = {c: row_values.get(c, pd.NA) for c in out.columns}
        out = pd.concat([out, pd.DataFrame([new_row], columns=out.columns)], ignore_index=True)
        changed_count = 1
        before_after = pd.DataFrame([{
            "Row": len(out) - 1, "Column": str(c), "Old value": "<new row>",
            "New value": str(v)
        } for c, v in row_values.items()])
    else:
        raise ValueError(f"Unsupported edit operation: {op}")
    return out, changed_count, before_after


def make_download(df, filename):
    buffer = io.BytesIO()
    if filename.lower().endswith(".csv"):
        df.to_csv(buffer, index=False)
        return buffer.getvalue(), "text/csv", "updated_data.csv"
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data")
    return buffer.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "updated_data.xlsx"


def make_backup_zip(df, source_filename, audit_log):
    """Create a downloadable backup containing the current workbook and audit log."""
    workbook_bytes, _, workbook_name = make_download(df, source_filename)
    audit_bytes = json.dumps(audit_log, default=str, indent=2).encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(workbook_name, workbook_bytes)
        archive.writestr("change_history.json", audit_bytes)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return buffer.getvalue(), f"excel_backup_{stamp}.zip"


def run_analysis(df, plan):
    filtered = apply_filters(df, plan.get("filters") or [])
    group = plan.get("group_by")
    agg_col = plan.get("aggregate_column")
    agg = plan.get("aggregate")
    if group in filtered.columns and agg_col in filtered.columns and agg in ("sum", "mean", "count", "min", "max"):
        numeric = pd.to_numeric(filtered[agg_col], errors="coerce") if agg != "count" else filtered[agg_col]
        work = filtered.assign(**{agg_col: numeric})
        return work.groupby(group, dropna=False)[agg_col].agg(agg).reset_index()
    if plan.get("select_columns"):
        cols = [c for c in plan["select_columns"] if c in filtered.columns]
        if cols:
            filtered = filtered[cols]
    limit = plan.get("limit")
    if isinstance(limit, int) and 0 < limit < 1000:
        filtered = filtered.head(limit)
    return filtered


def chart_result(df, plan):
    x, y = plan.get("chart_x"), plan.get("chart_y")
    if x not in df.columns or y not in df.columns:
        raise ValueError("AI selected chart columns that are not in the dataset.")
    data = df[[x, y]].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna()
    if data.empty:
        raise ValueError("No valid numeric data for this chart.")
    chart_type = plan.get("chart_type")
    if chart_type == "scatter":
        st.scatter_chart(data, x=x, y=y)
    elif chart_type == "line":
        st.line_chart(data.set_index(x)[y])
    else:
        st.bar_chart(data.set_index(x)[y])



def fast_lookup_command(df, command):
    """Handle simple record lookup commands locally; don't depend on an LLM JSON response."""
    text = command.strip().lower()
    match = re.search(
        r"\b(?:show|find|get|display|lookup)\s+(?:(?:employee|staff|student|customer|product|record|item)\s+)?(?:id\s*)?#?\s*(\d+)\b",
        text,
    )
    if not match:
        return None

    requested_id = match.group(1)
    # Prefer a column clearly representing a record identifier.
    id_candidates = [
        c for c in df.columns
        if re.search(r"(^|[^a-z])(id|employee.?id|staff.?id|student.?id|customer.?id|product.?id|record.?id|code|number)([^a-z]|$)", str(c).lower())
    ]
    if not id_candidates:
        return None

    # Use the strongest ID-like match, preferring a specific entity ID over generic "id".
    id_candidates.sort(key=lambda c: (("id" not in str(c).lower()) or str(c).lower() == "id", len(str(c))))
    id_col = id_candidates[0]
    series = df[id_col]
    numeric = pd.to_numeric(series, errors="coerce")
    matches = df[numeric == int(requested_id)]

    # If numeric matching doesn't work (IDs such as "E001"), compare normalized text.
    if matches.empty:
        matches = df[series.astype(str).str.strip().str.casefold() == requested_id.casefold()]

    # If user requested a particular field, return only that column when confidently found.
    requested_field = None
    field_terms = re.findall(r"\b(first name|last name|name|salary|department|dept|email|age|title|price|quantity|grade|marks|city|category|status)\b", text)
    if field_terms:
        term = field_terms[-1].replace(" ", "_")
        aliases = {
            "first_name": ["first name", "firstname", "given name"],
            "last_name": ["last name", "lastname", "surname", "family name"],
            "department": ["department", "dept"],
            "name": ["name"],
            "salary": ["salary", "pay", "wage"],
            "email": ["email", "e-mail"],
            "price": ["price", "unit price", "selling price"],
            "quantity": ["quantity", "qty", "stock"],
            "marks": ["marks", "score", "grade"],
        }
        terms = aliases.get(term, [term.replace("_", " ")])
        def normalized_column(col):
            name = re.sub(r"[^a-z0-9]+", " ", str(col).lower()).strip()
            name = re.sub(r"^(e|emp|employee|staff|student|customer|product) ", "", name)
            name = name.replace(" f ", " first ").replace(" l ", " last ")
            return name
        normalized = {c: normalized_column(c) for c in df.columns}
        col_match = next((c for c, n in normalized.items() if any(t in n for t in terms)), None)
        if term == "first_name" and col_match is None:
            col_match = next((c for c, n in normalized.items() if "name" in n and re.search(r"(^| )f( |$)|first|given", n)), None)
        if term == "last_name" and col_match is None:
            col_match = next((c for c, n in normalized.items() if "name" in n and re.search(r"(^| )l( |$)|last|surname|family", n)), None)
        if col_match is not None:
            requested_field = col_match

    if requested_field:
        matches = matches[[requested_field]]
    return ("lookup", matches, f"Found {len(matches):,} matching record(s) for {id_col} {requested_id}.")

def fast_count_command(df, command):
    text = command.strip().lower()
    if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", text):
        # Count all rows unless a department/category/name filter is explicitly requested.
        return ("message", f"Dataset contains {len(df):,} records across {len(df.columns)} columns.", "Dataset count")
    return None


def resolve_column(df, requested):
    """Match natural-language field names to real dataset headers."""
    requested_norm = re.sub(r"[^a-z0-9]+", " ", requested.lower()).strip()
    aliases = {
        "first name": ["first name", "firstname", "given name"],
        "last name": ["last name", "lastname", "surname", "family name"],
        "department": ["department", "dept"],
        "salary": ["salary", "pay", "wage"],
        "email": ["email", "e mail"],
        "employee id": ["employee id", "emp id", "staff id", "e id", "id"],
    }
    terms = aliases.get(requested_norm, [requested_norm])
    def norm_col(col):
        n = re.sub(r"[^a-z0-9]+", " ", str(col).lower()).strip()
        n = re.sub(r"^(employee|emp|staff|student|customer|product|e) ", "", n)
        n = n.replace(" f ", " first ").replace(" l ", " last ")
        return n
    candidates = [(c, norm_col(c)) for c in df.columns]
    for term in terms:
        exact = next((c for c, n in candidates if n == term), None)
        if exact is not None:
            return exact
    if requested_norm == "first name":
        return next((c for c, n in candidates if "name" in n and re.search(r"(^| )f( |$)|first|given", n)), None)
    if requested_norm == "last name":
        return next((c for c, n in candidates if "name" in n and re.search(r"(^| )l( |$)|last|surname|family", n)), None)
    return next((c for c, n in candidates if any(t in n for t in terms)), None)




def fast_natural_numeric_edit(df, command):
    """
    Interpret common plain-language numeric updates locally before calling the LLM.
    Examples:
      employee 1 salary increase by 10%
      increase employee 1 salary by 10%
      raise employee 1 salary 500
      employee 1 salary down 5 percent
    Only updates a single uniquely identified record and a clearly mapped numeric column.
    """
    text = command.strip().lower()
    if not text:
        return None

    # Identify an entity and numeric record ID in either "employee 1" or "employee id 1" form.
    entity_id = re.search(
        r"\b(employee|staff|student|customer|product|record|item)\s+(?:id\s*)?#?\s*(\d+)\b",
        text,
    )
    if not entity_id:
        entity_id = re.search(r"\b(?:id|record)\s*#?\s*(\d+)\b", text)
    if not entity_id:
        return None

    # Recognize natural-language direction words regardless of word order.
    increase_words = r"\b(increase|increases|increased|raising|raise|raises|raised|boost|boosts|boosted|higher|up|add|adds|added|grow|grows|grown)\b"
    decrease_words = r"\b(decrease|decreases|decreased|lower|lowers|lowered|reduce|reduces|reduced|cut|cuts|drop|drops|dropped|down)\b"
    inc = re.search(increase_words, text)
    dec = re.search(decrease_words, text)
    if bool(inc) == bool(dec):
        return None
    direction = "increase" if inc else "decrease"

    # A numeric amount must be explicitly supplied; percent wording is supported.
    amount_match = re.search(r"\bby\s*(-?\d+(?:\.\d+)?)\s*(%|percent|percentage)?(?=\s|$|[.,])", text)
    if not amount_match:
        amount_match = re.search(r"\b(-?\d+(?:\.\d+)?)\s*(%|percent|percentage)(?=\s|$|[.,])", text)
    if not amount_match:
        return None
    # If the command continues with another field/operation, let the multi-field
    # parser handle the complete sentence rather than applying only its first clause.
    trailing_text = text[amount_match.end():]
    if re.search(r"\b(and|with|also|then|plus)\b", trailing_text):
        possible_field_terms = [
            "first name", "last name", "age", "department", "dept", "email",
            "city", "state", "salary", "pay", "price", "cost", "quantity",
            "qty", "marks", "score", "sales", "profit", "discount", "balance",
            "status", "category", "title", "date"
        ]
        if any(re.search(rf"\b{re.escape(term)}\b", trailing_text) for term in possible_field_terms):
            return None

    amount = float(amount_match.group(1))
    is_percent = bool(amount_match.group(2))

    # Infer the intended field from actual headers plus common natural-language aliases.
    field_aliases = {
        "salary": ["salary", "pay", "wage", "compensation", "income"],
        "price": ["price", "cost", "rate", "amount"],
        "quantity": ["quantity", "qty", "stock", "units"],
        "age": ["age"],
        "marks": ["marks", "score", "grade", "points"],
        "sales": ["sales", "revenue", "turnover"],
        "profit": ["profit", "earnings"],
        "discount": ["discount"],
        "balance": ["balance", "account balance"],
    }
    chosen = None
    for label, terms in field_aliases.items():
        if any(re.search(rf"\b{re.escape(term)}\b", text) for term in terms):
            col = resolve_column(df, label)
            if col is not None:
                chosen = col
                break
    if chosen is None:
        # Match words in command to a column name after common header-prefix cleanup.
        normalized_headers = {
            c: re.sub(r"^(e|emp|employee|staff|student|customer|product)\s+", "",
                      re.sub(r"[^a-z0-9]+", " ", str(c).lower()).strip())
            for c in df.columns
        }
        mentioned = [
            c for c, norm in normalized_headers.items()
            if norm and any(re.search(rf"\b{re.escape(w)}\b", text) for w in norm.split())
        ]
        if len(mentioned) == 1:
            chosen = mentioned[0]
    if chosen is None:
        return None

    # Numeric-only updates are appropriate here; don't silently alter text/date fields.
    if not pd.api.types.is_numeric_dtype(df[chosen]):
        return None

    id_cols = [
        c for c in df.columns
        if re.search(r"(^|[^a-z])(id|employee.?id|staff.?id|student.?id|customer.?id|product.?id|record.?id)([^a-z]|$)", str(c).lower())
    ]
    if not id_cols:
        raise ValueError("I couldn't find a record ID column, so no update was made.")
    id_cols.sort(key=lambda c: (str(c).lower() in ("id", "e_id"), len(str(c))))
    id_col = id_cols[0]
    requested_id = entity_id.group(2) if entity_id.lastindex and entity_id.lastindex >= 2 else entity_id.group(1)
    numeric_ids = pd.to_numeric(df[id_col], errors="coerce")
    target = df[numeric_ids == int(requested_id)]
    if target.empty:
        target = df[df[id_col].astype(str).str.strip() == str(requested_id)]
    if len(target) != 1:
        raise ValueError(f"Record ID {requested_id} matched {len(target)} rows. No update was made.")

    row_idx = target.index[0]
    old = pd.to_numeric(pd.Series([df.at[row_idx, chosen]]), errors="coerce").iloc[0]
    if pd.isna(old):
        raise ValueError(f"The selected value in '{chosen}' isn't numeric. No update was made.")
    delta = old * amount / 100 if is_percent else amount
    new_value = old + delta if direction == "increase" else old - delta

    out = df.copy()
    out.at[row_idx, chosen] = new_value
    details = pd.DataFrame([{
        "Row": row_idx,
        "Column": str(chosen),
        "Old value": old,
        "New value": new_value,
    }])
    operation_text = "increased" if direction == "increase" else "decreased"
    amount_text = f"{abs(amount):g}%" if is_percent else f"{abs(amount):g}"
    summary = f"{chosen} for record {requested_id} {operation_text} by {amount_text}."
    return out, 1, details, summary



def fast_multi_edit_command(df, command):
    """Interpret and atomically apply multiple natural-language field updates to one record."""
    text = command.strip()
    lower = text.lower()
    entity_match = re.search(
        r"\b(?:employee|staff|student|customer|product|record|item|person)\s+(?:id\s*)?#?\s*(\d+)\b",
        lower,
    )
    if not entity_match:
        entity_match = re.search(r"\b(?:id|record)\s*#?\s*(\d+)\b", lower)
    if not re.search(r"\b(update|change|set|replace|make|put|edit)\b", lower) and not entity_match:
        return None

    id_cols = [c for c in df.columns if re.search(
        r"(^|[^a-z])(id|employee.?id|staff.?id|student.?id|customer.?id|product.?id|record.?id)([^a-z]|$)",
        str(c).lower()
    )]
    if entity_match:
        if not id_cols:
            raise ValueError("No ID column was found; no changes were made.")
        id_cols.sort(key=lambda c: (str(c).lower() not in ("id", "e_id"), len(str(c))))
        id_col = id_cols[0]
        numeric_ids = pd.to_numeric(df[id_col], errors="coerce")
        target = df[numeric_ids == int(entity_match.group(1))]
        if target.empty:
            target = df[df[id_col].astype(str).str.strip() == entity_match.group(1)]
    else:
        if not re.search(r"\b(employee|staff|student|customer|product|record|item|person)\b", lower):
            return None
        if len(df) == 0:
            raise ValueError("Dataset has no rows; no changes were made.")
        target = df.iloc[[0]]

    if len(target) != 1:
        raise ValueError(f"Record identifier matched {len(target)} rows. No changes were made.")

    # Canonicalize real headers, then add commonly spoken aliases.
    def norm_header(col):
        n = re.sub(r"[^a-z0-9]+", " ", str(col).lower()).strip()
        n = re.sub(r"^(employee|emp|staff|student|customer|product|e)\s+", "", n)
        n = re.sub(r"\bf\s+name\b", "first name", n)
        n = re.sub(r"\bl\s+name\b", "last name", n)
        n = re.sub(r"\bf\b", "first", n)
        n = re.sub(r"\bl\b", "last", n)
        return n.strip()

    aliases = {
        "first name": ["first name", "firstname", "given name", "forename"],
        "last name": ["last name", "lastname", "surname", "family name"],
        "department": ["department", "dept", "team", "division"],
        "salary": ["salary", "pay", "wage", "compensation", "income"],
        "email": ["email", "e mail", "e-mail"],
        "age": ["age", "years old"],
        "city": ["city", "town"],
        "state": ["state", "province"],
        "country": ["country"],
        "category": ["category", "type"],
        "status": ["status"],
        "title": ["title", "role", "job title"],
        "price": ["price", "cost", "unit price"],
        "quantity": ["quantity", "qty", "stock", "units"],
        "marks": ["marks", "score", "grade", "points"],
        "sales": ["sales", "revenue", "turnover"],
        "profit": ["profit", "earnings"],
        "discount": ["discount"],
        "balance": ["balance", "account balance"],
        "date": ["date", "joining date", "birth date"],
    }

    header_to_label = {}
    for col in df.columns:
        norm = norm_header(col)
        for label, terms in aliases.items():
            if norm in [re.sub(r"[^a-z0-9]+", " ", x.lower()).strip() for x in terms]:
                header_to_label[str(col)] = label
                break
        if str(col) not in header_to_label:
            header_to_label[str(col)] = norm

    # Create phrase patterns from dataset columns and aliases. Longest phrases win.
    phrase_map = {}
    for col, label in header_to_label.items():
        phrase_map[label] = col
        phrase_map[norm_header(col)] = col
        if label in aliases:
            for alias in aliases[label]:
                phrase_map[alias] = col
    # Handle common abbreviated headers e_f_name / e_l_name even when no alias matched.
    for col in df.columns:
        n = re.sub(r"[^a-z0-9]+", " ", str(col).lower()).strip()
        if re.fullmatch(r"(e|emp|employee)?\s*f\s*name", n):
            phrase_map["first name"] = col
        if re.fullmatch(r"(e|emp|employee)?\s*l\s*name", n):
            phrase_map["last name"] = col

    phrases = sorted(set(phrase_map), key=len, reverse=True)
    field_alt = "|".join(re.escape(x) for x in phrases if x)
    if not field_alt:
        return None
    field_re = re.compile(rf"(?<![a-z0-9])(?P<field>{field_alt})(?![a-z0-9])", re.I)

    mentions = list(field_re.finditer(text))
    # Keep only field mentions that have a likely assignment/update context nearby.
    parsed = []
    for i, match in enumerate(mentions):
        col = phrase_map.get(match.group("field").lower())
        if col is None:
            continue
        next_match = mentions[i + 1] if i + 1 < len(mentions) else None
        segment_end = next_match.start() if next_match else len(text)
        raw_value = text[match.end():segment_end].strip(" ,;.")
        # Remove conversational connectors and assignment verbs.
        raw_value = re.sub(r"^(?:(?:to|as|is|be|with|at|=)\s+)+", "", raw_value, flags=re.I)
        raw_value = re.sub(r"^(?:and|also|then|plus)\s+", "", raw_value, flags=re.I)
        raw_value = re.sub(r"\s+(?:and|also|with|then|plus)\s*$", "", raw_value, flags=re.I).strip(" ,;.")
        if not raw_value:
            continue

        # If the phrase before this field ends in a connector, this is likely another requested edit.
        prefix = text[:match.start()].lower()
        is_assignment = bool(re.search(
            r"(?:\bto\b|\bas\b|\bis\b|\bbe\b|\bwith\b|=|,|\band\b|\balso\b|\bmake\b|\bset\b|\bchange\b|\bupdate\b)",
            prefix[-70:]
        ))
        # Field/value formats like "age 42" and "department Sales" are natural-language assignments.
        if not is_assignment and not re.search(r"\b(update|change|set|replace|make|put|edit)\b", lower) and not entity_match:
            continue

        # Strip leftover leading connector from value. Avoid swallowing "with age 42".
        raw_value = re.sub(r"^(?:to|as|is|be|with|at|and|also|then|plus)\s+", "", raw_value, flags=re.I)
        # Handle relative numeric changes as a value operation.
        relative_amount = re.search(r"(-?\d+(?:\.\d+)?)\s*(%|percent|percentage)?", raw_value, re.I)
        local_prefix = re.split(r"\b(?:and|with|also|then|plus)\b|,", prefix, flags=re.I)[-1]
        direction_context = raw_value + " " + local_prefix[-60:]
        direction_match = re.search(
            r"\b(increase|raise|boost|add|higher|up|decrease|reduce|lower|cut|drop|down)\b",
            direction_context, re.I
        )
        if direction_match and relative_amount and pd.api.types.is_numeric_dtype(df[col]):
            old = pd.to_numeric(pd.Series([target.iloc[0][col]]), errors="coerce").iloc[0]
            if pd.isna(old):
                raise ValueError(f"Column '{col}' is not numeric for this record. No changes made.")
            amount = float(relative_amount.group(1))
            is_pct = bool(relative_amount.group(2))
            delta = old * amount / 100 if is_pct else amount
            is_increase = bool(re.search(r"\b(increase|raise|boost|add|higher|up)\b", direction_context, re.I))
            new_value = old + delta if is_increase else old - delta
            parsed.append((col, new_value))
        else:
            # Remove final phrase noise such as "please", "thanks"; retain meaningful value text.
            raw_value = re.sub(r"\s+(?:please|thanks|thank you)$", "", raw_value, flags=re.I).strip()
            parsed.append((col, raw_value))

    # Deduplicate repeated mentions of the same field; ambiguous repeated assignments are rejected.
    if not parsed:
        return None
    by_col = {}
    for col, value in parsed:
        if col in by_col and str(by_col[col]) != str(value):
            raise ValueError(f"Conflicting values were requested for '{col}'. No changes made.")
        by_col[col] = value

    # Do not make edits based only on a field name with no value or if the command asks for a lookup.
    if re.search(r"\b(show|find|get|list|which|how many|compare)\b", lower) and not re.search(r"\b(update|change|set|replace|make|put|edit)\b", lower):
        return None

    out = df.copy()
    row_idx = target.index[0]
    details = []
    for col, value in by_col.items():
        old = out.at[row_idx, col]
        # Keep numeric column values numeric when user enters a number.
        if pd.api.types.is_numeric_dtype(out[col]):
            numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            if pd.isna(numeric_value):
                raise ValueError(f"'{value}' is not a valid numeric value for '{col}'. No changes made.")
            value = numeric_value
        out.at[row_idx, col] = value
        details.append({"Row": row_idx, "Column": str(col), "Old value": str(old), "New value": str(value)})

    details_df = pd.DataFrame(details)
    rec_id = entity_match.group(1) if entity_match else str(row_idx)
    return out, len(details), details_df, f"Updated record {rec_id}: {len(details)} field(s) changed."


def fast_header_aware_edit(df, command):
    """
    Header-first local command interpreter:
    inspect actual uploaded column names, locate a uniquely identified record,
    map natural field wording to a real column, and apply a clear SET update.
    This handles generic entities (product, employee, student, order, part, etc.)
    based on the workbook's own headers instead of a fixed dataset schema.
    """
    text = command.strip()
    lower = text.casefold()
    if not re.search(r"\b(update|change|set|edit|modify|make|replace|put)\b", lower):
        return None

    # Extract entity + record identifier (e.g. product 1001, order ID A-22).
    entity_match = re.search(
        r"\b(?:(?:update|change|set|edit|modify|make|replace|put)\s+)?([a-z][a-z0-9_-]{1,30})\s+(?:id\s*)?#?\s*([a-z0-9][a-z0-9_-]*)\b",
        lower
    )
    if not entity_match:
        return None
    entity, requested_id = entity_match.group(1), entity_match.group(2)

    # Inspect the actual workbook headers for identifier columns.
    id_cols = []
    for col in df.columns:
        norm = re.sub(r"[^a-z0-9]+", " ", str(col).casefold()).strip()
        if re.search(r"\b(id|code|number|no)\b", norm):
            id_cols.append(col)

    if not id_cols:
        return None

    # Prefer an ID header that mentions the command's entity (Product_ID, Employee ID, etc.).
    scored = []
    for col in id_cols:
        norm = re.sub(r"[^a-z0-9]+", " ", str(col).casefold()).strip()
        score = int(entity in norm)
        if norm in ("id", "record id", "code", "number"):
            score += 0.25
        scored.append((score, col))
    best_score = max(x[0] for x in scored)
    best = [c for score, c in scored if score == best_score]
    if len(best) != 1:
        if len(id_cols) == 1:
            best = id_cols
        else:
            return None
    id_col = best[0]
    series = df[id_col].astype(str).str.strip().str.casefold()
    target = df[series == requested_id.casefold()]
    if target.empty:
        numeric_id = pd.to_numeric(pd.Series([requested_id]), errors="coerce").iloc[0]
        if pd.notna(numeric_id):
            target = df[pd.to_numeric(df[id_col], errors="coerce") == numeric_id]
    if len(target) != 1:
        return None

    # Build header vocabulary from the actual file. Remove common unit/currency suffixes
    # so "selling price" can map to Selling_Price_INR, and "stock" to Stock_Quantity.
    stop_words = {"inr", "usd", "eur", "gbp", "rs", "rupees", "percent", "percentage"}
    alias_map = {
        "selling price": ["selling price", "sale price", "sell price", "price"],
        "cost price": ["cost price", "purchase price", "buying price", "cost"],
        "stock quantity": ["stock quantity", "stock", "quantity", "qty", "units"],
        "product name": ["product name", "item name", "name", "description"],
        "profit": ["profit", "profit per unit", "earnings"],
        "revenue": ["revenue", "sales", "turnover"],
        "salary": ["salary", "pay", "wage", "compensation"],
        "first name": ["first name", "firstname", "given name", "forename"],
        "last name": ["last name", "lastname", "surname", "family name"],
        "department": ["department", "dept", "division", "team"],
        "age": ["age", "years old"],
        "email": ["email", "e mail"],
        "marks": ["marks", "score", "grade", "points"],
        "status": ["status", "state"],
        "category": ["category", "type"],
        "supplier": ["supplier", "vendor"],
        "rating": ["rating", "review score"],
        "date": ["date", "joining date", "order date"],
    }

    def norm_header(col):
        return re.sub(r"[^a-z0-9]+", " ", str(col).casefold()).strip()

    candidates = []
    for col in df.columns:
        if col == id_col:
            continue
        header = norm_header(col)
        tokens = [w for w in header.split() if w not in stop_words and w not in {"employee", "product", "student", "customer", "order", "part", "e"}]
        cleaned = " ".join(tokens)
        phrases = {header, cleaned}
        for canonical, aliases in alias_map.items():
            alias_tokens = [re.sub(r"[^a-z0-9]+", " ", a.casefold()).strip() for a in aliases]
            if cleaned == canonical or cleaned in alias_tokens or any(a == cleaned for a in alias_tokens):
                phrases.update(aliases)
                phrases.add(canonical)
        # Detect header phrase in command with word boundaries, favor longest specific header.
        matched = [p for p in phrases if p and re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", lower)]
        if matched:
            candidates.append((max(map(len, matched)), col, matched))
    if not candidates:
        return None
    candidates.sort(reverse=True, key=lambda x: x[0])
    longest = candidates[0][0]
    selected = [x for x in candidates if x[0] == longest]
    if len(selected) != 1:
        return None
    col = selected[0][1]

    # Parse a clear new value after "to/as/="; keep textual values supported too.
    value_match = re.search(r"(?:\bto\b|\bas\b|=)\s*(.+?)\s*(?:please)?$", text, flags=re.I)
    if not value_match:
        return None
    raw_value = value_match.group(1).strip(" '\".,;")
    if not raw_value:
        return None

    # If a second field/update clause follows, leave it to the multi-field parser
    # rather than accidentally swallowing the rest of the sentence into this value.
    if re.search(r"\b(and|also|with|then)\b", raw_value, flags=re.I):
        return None

    value = raw_value
    if pd.api.types.is_numeric_dtype(df[col]):
        numeric = pd.to_numeric(pd.Series([raw_value]), errors="coerce").iloc[0]
        if pd.isna(numeric):
            return None
        value = numeric
    elif pd.api.types.is_bool_dtype(df[col]):
        if raw_value.casefold() in {"true", "yes", "1", "active"}:
            value = True
        elif raw_value.casefold() in {"false", "no", "0", "inactive"}:
            value = False
        else:
            return None

    row_idx = target.index[0]
    old_value = df.at[row_idx, col]
    updated = df.copy()
    updated.at[row_idx, col] = value
    detail = pd.DataFrame([{
        "Row": row_idx, "Column": str(col), "Old value": str(old_value), "New value": str(value)
    }])
    return updated, 1, detail, f"Updated record {requested_id}: {col} changed."


def fast_structural_command(df, command):
    """Deterministic row/column operations, including row-wise copy from existing columns."""
    text = command.strip()
    lower = text.casefold()
    norm = lambda x: re.sub(r"[^a-z0-9]+", " ", str(x).casefold()).strip()

    # Add a column, optionally populate each row from a previously existing column,
    # a literal value, or a comma/semicolon-separated list of values.
    add_col = re.search(r"\b(?:add|create|insert|append)\s+(?:a\s+|new\s+)?column\s+(.+)$", text, re.I)
    if add_col:
        tail = add_col.group(1).strip().strip("`\"'")
        name = tail
        source_col = None
        fill_value = None
        values = None

        # Syntax examples: "Add column e_work from e_id", "Add column e_work using employee_id",
        # "Add column e_work and copy values from e_id", "Add column Flag with value Active".
        source_match = re.search(r"\s+(?:from|using|copy(?:\s+values)?\s+from|based\s+on|same\s+as)\s+(.+)$", tail, re.I)
        literal_match = re.search(r"\s+with\s+(?:value\s+)?(.+)$", tail, re.I)
        list_match = re.search(r"\s+(?:with\s+values|values)\s*[:=]\s*(.+)$", tail, re.I)
        populate = re.search(r"\s+and\s+(?:fill|populate|copy)\s+(?:it\s+)?(?:row\s+by\s+row\s+)?(?:from|with|using)\s+(.+)$", tail, re.I)

        if populate:
            name = tail[:populate.start()].strip().strip("`\"'")
            source_requested = populate.group(1).strip().strip("`\"'")
            matches = [c for c in df.columns if norm(c) == norm(source_requested)]
            if len(matches) != 1:
                raise ValueError(f"Source column '{source_requested}' did not uniquely match an existing header. Nothing changed.")
            source_col = matches[0]
        elif source_match:
            name = tail[:source_match.start()].strip().strip("`\"'")
            source_requested = source_match.group(1).strip().strip("`\"'")
            matches = [c for c in df.columns if norm(c) == norm(source_requested)]
            if len(matches) != 1:
                raise ValueError(f"Source column '{source_requested}' did not uniquely match an existing header. Nothing changed.")
            source_col = matches[0]
        elif list_match:
            name = tail[:list_match.start()].strip().strip("`\"'")
            values = [v.strip().strip("`\"'") for v in re.split(r"[,;]", list_match.group(1))]
            if len(values) != len(df):
                raise ValueError(f"You supplied {len(values)} values but the sheet has {len(df)} data rows. Give exactly one value per row.")
        elif literal_match:
            name = tail[:literal_match.start()].strip().strip("`\"'")
            fill_value = literal_match.group(1).strip().lstrip("=").strip().strip("`\"'")

        if not name:
            raise ValueError("Please specify the new column header.")
        if name in df.columns:
            raise ValueError(f"Column '{name}' already exists. Nothing changed.")
        out = df.copy()
        if source_col is not None:
            out[name] = out[source_col].copy()
            description = f"Copied each row from existing column '{source_col}'."
            new_value_display = f"Row-wise copy from {source_col}"
        elif values is not None:
            out[name] = values
            description = "Added one supplied value per data row."
            new_value_display = "Individual values by row"
        else:
            out[name] = fill_value
            description = "Filled all rows with the supplied value." if fill_value is not None else "Added as a blank column."
            new_value_display = "<blank>" if fill_value is None else fill_value
        details = pd.DataFrame([{
            "Action": "Added column", "Column": name,
            "Old value": "<column absent>", "New value": new_value_display,
            "Source column": str(source_col) if source_col is not None else ""
        }])
        return out, len(out), details, f"Added column '{name}'. {description}"

    # Add a row by specifying existing header/value pairs, e.g. "add row with ID 10, name Sam, age 25".
    add_row = re.search(r"\b(?:add|insert|append|create)\s+(?:a\s+|new\s+)?(?:row|record)\b(.*)$", text, re.I)
    if add_row:
        tail = add_row.group(1).strip(" :;,.\")").strip()
        if not tail or re.search(r"\b(blank|empty)\b", tail, re.I):
            new_row = {c: pd.NA for c in df.columns}
        else:
            # Parse exact existing headers followed by their values, separated by commas/semicolons.
            row_values = {}
            parts = [p.strip() for p in re.split(r"[,;]", tail) if p.strip()]
            for part in parts:
                pair = re.match(r"(.+?)\s*(?:=|:|\s+to\s+|\s+is\s+|\s+)\s*(.+)$", part, re.I)
                if not pair:
                    continue
                requested_header = pair.group(1).strip().strip("`\"'")
                value = pair.group(2).strip().strip("`\"'")
                matches = [c for c in df.columns if norm(c) == norm(requested_header)]
                if len(matches) == 1:
                    row_values[matches[0]] = value
            if not row_values:
                # Leave complex/freeform row creation to the AI planner.
                return None
            new_row = {c: row_values.get(c, pd.NA) for c in df.columns}
        out = pd.concat([df, pd.DataFrame([new_row], columns=df.columns)], ignore_index=True)
        details = pd.DataFrame([{"Action": "Added row", "Column": str(c), "Old value": "<new row>", "New value": str(v)} for c, v in new_row.items() if pd.notna(v)])
        return out, 1, details, "Added one new row. Unspecified columns are blank."

    # Delete/drop a named column; match the real header, not a guessed alias.
    if re.search(r"\b(delete|remove|drop)\s+(?:the\s+)?(?:column|field)\b", lower):
        tail = re.sub(r"^.*?\b(?:column|field)\b", "", text, flags=re.I).strip(" :\"'")
        matches = [c for c in df.columns if norm(c) == norm(tail)]
        if len(matches) == 1:
            col = matches[0]
            out = df.drop(columns=[col])
            details = pd.DataFrame([{"Action":"Deleted column","Column":str(col),"Old value":"column and its values","New value":"removed"}])
            return out, 1, details, f"Deleted column '{col}'."
        if tail:
            raise ValueError(f"Couldn't uniquely match column '{tail}' to the uploaded headers. Nothing changed.")

    # Delete one record by explicit ID, or by 1-based row number.
    delete_record = re.search(r"\b(delete|remove|drop)\s+(?:the\s+)?(?:row|record)\b", lower)
    delete_entity = re.search(r"\b(delete|remove|drop)\s+(?:the\s+)?(?:employee|staff|student|customer|product|order|part|item)\s+(?:id\s*)?#?\s*([A-Za-z0-9_-]+)\b", text, re.I)
    if delete_record or delete_entity:
        id_match = re.search(r"\b(?:id|number|no\.?|#)\s*[:#]?\s*([A-Za-z0-9_-]+)\b", text, re.I)
        row_match = re.search(r"\b(?:row|record)\s+(?:number\s+)?#?(\d+)\b", text, re.I)
        if delete_entity:
            value = delete_entity.group(2)
            id_cols = [c for c in df.columns if re.search(r"\b(id|code|number|no)\b", norm(c))]
            candidates = [(c, df[df[c].astype(str).str.strip().str.casefold() == value.casefold()]) for c in id_cols]
            candidates = [(c, m) for c, m in candidates if not m.empty]
            if len(candidates) != 1 or len(candidates[0][1]) != 1:
                raise ValueError(f"Record identifier '{value}' wasn't a unique match. Nothing changed.")
            idx = candidates[0][1].index[0]
        elif id_match:
            value = id_match.group(1)
            id_cols = [c for c in df.columns if re.search(r"\b(id|code|number|no)\b", norm(c))]
            candidates = [(c, df[df[c].astype(str).str.strip().str.casefold() == value.casefold()]) for c in id_cols]
            candidates = [(c, m) for c, m in candidates if not m.empty]
            if len(candidates) != 1 or len(candidates[0][1]) != 1:
                raise ValueError(f"Record identifier '{value}' wasn't a unique match. Nothing changed.")
            idx = candidates[0][1].index[0]
        elif row_match:
            num = int(row_match.group(1))
            if num < 1 or num > len(df):
                raise ValueError(f"Row number {num} is outside the dataset. Nothing changed.")
            idx = df.index[num-1]
        else:
            raise ValueError("Specify a unique record ID or row number to delete. Nothing changed.")
        out = df.drop(index=idx).reset_index(drop=True)
        details = pd.DataFrame([{"Action":"Deleted row","Row":str(idx),"Old value":"record","New value":"removed"}])
        return out, 1, details, "Deleted the requested row."
    return None

def fast_numeric_analysis(df, command):
    """Run straightforward arithmetic/statistical questions directly on actual columns."""
    text = command.strip().casefold()
    if re.search(r"\b(update|change|set|edit|delete|remove|add|insert|create)\b", text):
        return None
    operation = None
    if re.search(r"\b(average|avg|mean)\b", text): operation = "mean"
    elif re.search(r"\b(total|sum|summation)\b", text): operation = "sum"
    elif re.search(r"\b(minimum|min|lowest|smallest)\b", text): operation = "min"
    elif re.search(r"\b(maximum|max|highest|largest)\b", text): operation = "max"
    if not operation:
        return None

    # Resolve a field from actual headers, including headers with prefixes/units.
    norm = lambda x: re.sub(r"[^a-z0-9]+", " ", str(x).casefold()).strip()
    header_candidates = []
    for col in df.columns:
        h = norm(col)
        cleaned = re.sub(r"^(employee|emp|staff|student|customer|product|item|e)\s+", "", h)
        cleaned = re.sub(r"\b(inr|usd|eur|gbp|rupees|percent|percentage)\b", "", cleaned).strip()
        if cleaned and (re.search(rf"(?<![a-z0-9]){re.escape(cleaned)}(?![a-z0-9])", text) or
                       re.search(rf"(?<![a-z0-9]){re.escape(h)}(?![a-z0-9])", text)):
            if pd.api.types.is_numeric_dtype(df[col]) or pd.to_numeric(df[col], errors="coerce").notna().any():
                header_candidates.append(col)
    if not header_candidates:
        return None
    # Prefer the longest specific header match; don't choose arbitrarily on a tie.
    scores = [(len(norm(c)), c) for c in header_candidates]
    best_len = max(x[0] for x in scores)
    best = [c for n,c in scores if n == best_len]
    if len(best) != 1:
        return None
    col = best[0]
    values = pd.to_numeric(df[col], errors="coerce").dropna()
    if values.empty:
        raise ValueError(f"No numeric values found in '{col}'.")
    result = {"mean":values.mean(), "sum":values.sum(), "min":values.min(), "max":values.max()}[operation]
    label = {"mean":"Average","sum":"Total","min":"Minimum","max":"Maximum"}[operation]
    result_df = pd.DataFrame([{label:result, "Column":str(col), "Values counted":len(values)}])
    return ("analysis", result_df, f"{label} {col}: {result:g} (from {len(values)} numeric values).")

upload = st.file_uploader("Upload Excel, CSV, or workbook data", type=["xlsx", "xls", "csv"])
if upload:
    try:
        signature = f"{upload.name}:{upload.size}"
        if st.session_state.get("file_signature") != signature:
            df_loaded = read_upload(upload)
            st.session_state.dataset = df_loaded
            # Backend-only version history for reliable undo/redo. Store snapshots
            # after each committed operation; pending previews are not history.
            st.session_state.history = [df_loaded.copy(deep=True)]
            st.session_state.history_index = 0
            st.session_state.audit_log = []
            st.session_state.file_signature = signature
            st.session_state.file_name = upload.name
            st.session_state.profile = profile_data(df_loaded)
            st.session_state.pending_edit = None
            st.session_state.last_result = None

        chatbot_tab, history_tab = st.tabs(["Chatbot", "History"])
        with chatbot_tab:
            df = st.session_state.dataset
            profile = st.session_state.profile
            st.caption(f"Data ready: {len(df):,} rows × {len(df.columns)} columns. Column types, missing values, and sample rows profiled automatically.")

            command = st.text_input("Your command", placeholder="Find employee ID 1 and show first name")
            if st.button("Run command", type="primary", disabled=not command.strip()):
                st.session_state.current_command = command.strip()
                # Clear the prior command's output so the interface shows only this request.
                st.session_state.last_result = None
                st.session_state.pending_edit = None
                st.session_state.edit_details = None
                try:
                    # Deterministic local operations first: structural edits and basic arithmetic.
                    structural = fast_structural_command(df, command)
                    numeric_analysis = fast_numeric_analysis(df, command) if structural is None else None
                    if structural is not None:
                        new_df, count, details, summary = structural
                        st.session_state.pending_edit = new_df
                        st.session_state.edit_count = count
                        st.session_state.edit_summary = summary
                        st.session_state.edit_details = details
                        st.session_state.last_result = None
                        handled_multi_edit = True
                    elif numeric_analysis is not None:
                        st.session_state.last_result = numeric_analysis
                        st.session_state.pending_edit = None
                        handled_multi_edit = True
                    else:
                        handled_multi_edit = False
                    # Header-first local understanding: use actual uploaded columns and ID fields.
                    header_edit = fast_header_aware_edit(df, command) if not handled_multi_edit else None
                    natural_edit = header_edit if header_edit is not None else fast_natural_numeric_edit(df, command) if not handled_multi_edit else None
                    multi_edit = natural_edit if natural_edit is not None else fast_multi_edit_command(df, command) if not handled_multi_edit else None
                    if not handled_multi_edit and multi_edit is not None:
                        new_df, count, details, summary = multi_edit
                        st.session_state.pending_edit = new_df
                        st.session_state.edit_count = count
                        st.session_state.edit_summary = summary
                        st.session_state.edit_details = details
                        st.session_state.last_result = None
                        quick_result = None
                        count_result = None
                        handled_multi_edit = True
                    elif not handled_multi_edit:
                        quick_result = fast_lookup_command(df, command)
                        count_result = fast_count_command(df, command) if quick_result is None else None
                        if quick_result is not None or count_result is not None:
                            st.session_state.last_result = quick_result if quick_result is not None else count_result
                            st.session_state.pending_edit = None
                        else:
                            try:
                                plan = ask_ai(command, profile)
                            except Exception as first_ai_error:
                                # Retry once with a repair-focused instruction if the initial model
                                # response was malformed/incomplete. Technical details stay backend-side.
                                retry_prompt = (
                                    "Re-read the complete original command and dataset profile. "
                                    "Return one complete valid JSON plan only; do not output code or prose. "
                                    f"Original user request: {command}. "
                                    f"Previous response problem: {type(first_ai_error).__name__}"
                                )
                                plan = ask_ai(retry_prompt, profile)
                            # Second-pass backend recovery: if the first AI plan is incomplete,
                            # ask the model to re-analyze the original full request and data.
                            try:
                                if plan.get("action") == "edit":
                                    plan = auto_resolve_edit_target(df, plan, command)
                                    validate_plan_columns(df, plan)
                            except Exception as first_plan_error:
                                repair_command = (
                                    "Re-analyze the ENTIRE original user request and dataset. "
                                    "Fix the prior plan error and return a complete valid JSON plan. "
                                    "Do not omit any requested clauses or operations.\n"
                                    f"Original request: {command}\n"
                                    f"Previous plan: {json.dumps(plan, default=str)}\n"
                                    f"Validation problem: {str(first_plan_error)}"
                                )
                                plan = ask_ai(repair_command, profile)
                                if plan.get("action") == "edit":
                                    plan = auto_resolve_edit_target(df, plan, command)
                                    validate_plan_columns(df, plan)
                            action = plan.get("action")
                            if action == "unsupported":
                                plan = ask_ai(
                                    "Re-read the COMPLETE original request and the actual dataset headers/sample row. "
                                    "Interpret every clause and every requested operation in order. "
                                    "Do not omit any update. Use exact existing headers. If user explicitly asks to add a row, "
                                    "column, or formula, represent that explicitly; never create these without instruction. "
                                    "Return a valid JSON plan and do not use unsupported if the task is clear.\n"
                                    f"Original command: {command}\nDataset profile: {json.dumps(profile, default=str)}"
                                )
                                action = plan.get("action")
                            # A model may incorrectly label an explicit add-row/column request
                            # as unsupported. Re-ask once with the full command and actual schema.
                            if action == "unsupported" and re.search(r"\b(add|insert|create|append|new column|new row|new record)\b", command, re.I):
                                plan = ask_ai(
                                    "Re-analyze the full user request against exact dataset headers. "
                                    "Do not return unsupported for a clear add-row/column request. "
                                    "Only add a row or column when explicitly requested; formula only when explicitly requested. "
                                    "Return valid JSON plan with every requested instruction.\n"
                                    f"Original request: {command}\nDataset profile: {json.dumps(profile, default=str)}"
                                )
                                action = plan.get("action")
                            if action == "lookup":
                                result = apply_filters(df, plan.get("filters") or [])
                                requested_cols = plan.get("select_columns") or []
                                invalid_cols = [c for c in requested_cols if c not in result.columns]
                                if invalid_cols:
                                    raise ValueError(f"AI selected unknown columns: {invalid_cols}")
                                if requested_cols:
                                    result = result[requested_cols]
                                limit = plan.get("limit")
                                if isinstance(limit, int) and 0 < limit <= 500:
                                    result = result.head(limit)
                                st.session_state.last_result = ("lookup", result, plan.get("summary", "Matching records"))
                            elif action == "analysis":
                                result = run_analysis(df, plan)
                                st.session_state.last_result = ("analysis", result, plan.get("summary", "Analysis result"))
                            elif action == "chart":
                                chart_data = apply_filters(df, plan.get("filters") or [])
                                st.session_state.last_result = ("chart", (plan, chart_data), plan.get("summary", "Chart"))
                            elif action in ("edit", "add_column", "add_row"):
                                if action == "add_column":
                                    plan["operation"] = "add_column"
                                elif action == "add_row":
                                    plan["operation"] = "add_row"
                                plan = auto_resolve_edit_target(df, plan, command)
                                validate_plan_columns(df, plan)
                                try:
                                    new_df, count, details = execute_edit(df, plan)
                                except Exception as first_execution_error:
                                    repair_prompt = (
                                        "Repair the full edit plan after backend validation failed. "
                                        "Analyze every clause of the original command, map only real columns, "
                                        "include all requested edits in ordered steps, and return valid JSON. "
                                        "Do not invent records or values.\n"
                                        f"Original command: {command}\n"
                                        f"Previous plan: {json.dumps(plan, default=str)}\n"
                                        f"Backend issue: {type(first_execution_error).__name__}"
                                    )
                                    repaired_plan = ask_ai(repair_prompt, profile)
                                    if repaired_plan.get("action") != "edit":
                                        raise ValueError("Repair did not return a valid edit plan.")
                                    repaired_plan = auto_resolve_edit_target(df, repaired_plan, command)
                                    validate_plan_columns(df, repaired_plan)
                                    new_df, count, details = execute_edit(df, repaired_plan)
                                    plan = repaired_plan
                                st.session_state.pending_edit = new_df
                                st.session_state.edit_count = count
                                st.session_state.edit_summary = plan.get("summary", "Update prepared")
                                st.session_state.edit_details = details
                                st.session_state.last_result = None
                            else:
                                st.session_state.last_result = ("message", plan.get("summary", "I couldn't safely interpret that request. Please rephrase it."), "Response")
                except Exception as exc:
                    # Log the technical detail server-side for debugging; keep the interface concise.
                    print(f"[Universal Excel AI backend validation/recovery] {type(exc).__name__}: {exc}")
                    st.error(f"Command failed: {type(exc).__name__}: {exc}")
                    st.caption("No change was applied. This displays the real error to help troubleshoot instead of hiding it behind a generic message.")

            result_state = st.session_state.get("last_result")
            if result_state:
                kind, result, summary = result_state
                st.write(summary)
                if kind in ("lookup", "analysis"):
                    st.caption(f"Result: {len(result):,} rows")
                    st.dataframe(result.head(200), use_container_width=True)
                elif kind == "chart":
                    try:
                        chart_plan, chart_data = result
                        chart_result(chart_data, chart_plan)
                    except Exception as exc:
                        st.warning(str(exc))
                else:
                    st.write(result)

            pending = st.session_state.get("pending_edit")
            if pending is not None:
                st.success(f"{st.session_state.edit_summary} · Records affected: {st.session_state.edit_count:,}")
                details = st.session_state.get("edit_details")
                if details is not None and not details.empty:
                    st.dataframe(details.head(100), use_container_width=True)
                st.dataframe(pending.head(100), use_container_width=True)
                if st.button("Apply update", type="primary"):
                    committed = pending.copy(deep=True)
                    history = st.session_state.get("history", [st.session_state.dataset.copy(deep=True)])
                    history_index = int(st.session_state.get("history_index", len(history) - 1))
                    # If user undid then makes a new change, discard the obsolete redo branch.
                    history = history[:history_index + 1]
                    history.append(committed.copy(deep=True))
                    # Keep the newest 50 versions to control server memory use.
                    if len(history) > 50:
                        history = history[-50:]
                    st.session_state.history = history
                    st.session_state.history_index = len(history) - 1
                    st.session_state.dataset = committed
                    st.session_state.pending_edit = None
                    audit = st.session_state.setdefault("audit_log", [])
                    details_for_log = st.session_state.get("edit_details")
                    audit.append({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "command": st.session_state.get("current_command", "Manual update"),
                        "summary": st.session_state.get("edit_summary", "Update applied"),
                        "affected": int(st.session_state.get("edit_count", 0)),
                        "details": details_for_log.astype(object).where(pd.notna(details_for_log), None).to_dict("records") if isinstance(details_for_log, pd.DataFrame) and not details_for_log.empty else [],
                    })
                    st.session_state.audit_log = audit[-200:]
                    st.session_state.last_result = ("message", "Update applied and saved to backend history. Use Undo/Redo arrows to move between versions.", "Done")
                    st.rerun()

            # Undo/redo operates on backend DataFrame snapshots. The user sees only
            # a short status message after clicking an arrow; no history dump is shown.
            history = st.session_state.get("history", [st.session_state.dataset.copy(deep=True)])
            history_index = int(st.session_state.get("history_index", len(history) - 1))
            st.caption(f"Version {history_index + 1} of {len(history)}")
            undo_col, redo_col = st.columns(2)
            with undo_col:
                if st.button("← Undo", disabled=history_index <= 0, use_container_width=True):
                    history_index -= 1
                    st.session_state.history_index = history_index
                    st.session_state.dataset = history[history_index].copy(deep=True)
                    st.session_state.pending_edit = None
                    st.session_state.setdefault("audit_log", []).append({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "command": "Undo button",
                        "summary": f"Restored version {history_index + 1}",
                        "affected": 0,
                        "details": [],
                    })
                    st.session_state.audit_log = st.session_state.audit_log[-200:]
                    st.session_state.last_result = ("message", "Undo completed. Previous dataset version restored.", "Undo")
                    st.rerun()
            with redo_col:
                if st.button("Redo →", disabled=history_index >= len(history) - 1, use_container_width=True):
                    history_index += 1
                    st.session_state.history_index = history_index
                    st.session_state.dataset = history[history_index].copy(deep=True)
                    st.session_state.pending_edit = None
                    st.session_state.setdefault("audit_log", []).append({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "command": "Redo button",
                        "summary": f"Restored version {history_index + 1}",
                        "affected": 0,
                        "details": [],
                    })
                    st.session_state.audit_log = st.session_state.audit_log[-200:]
                    st.session_state.last_result = ("message", "Redo completed. Next dataset version restored.", "Redo")
                    st.rerun()

            data, mime, filename = make_download(st.session_state.dataset, st.session_state.file_name)
            st.download_button("Download current dataset", data=data, file_name=filename, mime=mime)

        with history_tab:
            st.subheader("Change history")
            st.caption("This tab is optional: change details are shown only here. The log records successfully applied updates, not uncommitted previews.")
            audit_log = st.session_state.get("audit_log", [])
            if audit_log:
                overview = pd.DataFrame([
                    {"#": i + 1, "Time": item.get("timestamp", ""), "Command": item.get("command", ""),
                     "Change": item.get("summary", ""), "Affected": item.get("affected", 0)}
                    for i, item in enumerate(audit_log)
                ])
                st.dataframe(overview, use_container_width=True, hide_index=True)
                selected = st.selectbox(
                    "Open change details",
                    options=list(range(len(audit_log))),
                    format_func=lambda i: f"{i + 1}. {audit_log[i].get('timestamp', '')} — {audit_log[i].get('summary', 'Update')}",
                    key="history_detail_selection",
                )
                selected_item = audit_log[selected]
                st.markdown(f"**Command:** {selected_item.get('command', '')}")
                st.markdown(f"**Result:** {selected_item.get('summary', '')} · **Affected:** {selected_item.get('affected', 0)}")
                detail_records = selected_item.get("details", [])
                if detail_records:
                    st.dataframe(pd.DataFrame(detail_records), use_container_width=True, hide_index=True)
                else:
                    st.caption("No cell-level detail was recorded for this operation.")
                if st.button("Clear change history", key="clear_audit_history"):
                    st.session_state.audit_log = []
                    st.session_state.pop("history_detail_selection", None)
                    st.success("Visible change history cleared. Undo/Redo version snapshots are preserved.")
                    st.rerun()
            else:
                st.info("No applied changes have been recorded yet.")
                if st.button("Clear change history", key="clear_audit_history_empty", disabled=True):
                    pass

            backup_bytes, backup_name = make_backup_zip(
                st.session_state.dataset,
                st.session_state.file_name,
                st.session_state.get("audit_log", []),
            )
            st.download_button(
                "Download backup (workbook + history)",
                data=backup_bytes,
                file_name=backup_name,
                mime="application/zip",
                help="Downloads a ZIP containing the current Excel/CSV data and the change-history JSON log.",
                use_container_width=True,
            )
            st.caption("Backup includes the current dataset and the visible audit log. Undo/Redo snapshots remain in the active Streamlit session and are not included.")
    except Exception as exc:
        st.error(f"File processing failed: {exc}")
else:
    st.caption("Upload a file to begin. Data profiling runs automatically.")

with st.expander("Examples"):
    st.caption("How many records are there? · Show employee ID 1 first name · Find products in category Electronics · Summarize sales by region · Increase salary by 5% for department IT")
