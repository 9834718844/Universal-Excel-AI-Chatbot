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
    instructions = """
You are a careful universal spreadsheet analyst. Dataset profile:
PROFILE_PLACEHOLDER

You are NOT a Python code generator. Never return Python code, functions, explanations, or markdown. Return exactly ONE valid JSON object and no text before or after it. If unsure, action must be "unsupported".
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
  "chart_y": null
}
Allowed action: lookup|edit|analysis|chart|unsupported
Allowed filters: array of {column, operator, value}, operator equals|contains|greater_than|less_than|greater_equal|less_equal|not_equals|starts_with|ends_with|is_empty|not_empty
Allowed operation: set_value|increase_percent|decrease_percent|sort|remove_duplicates|fill_missing|add_column_formula|rename_column|drop_column|none
Allowed formula: sum|difference|product|ratio|profit|margin_percent
Allowed aggregate: sum|mean|count|min|max
Allowed chart: bar|line|scatter|histogram
Natural-language understanding:
- Interpret the complete sentence, simple everyday wording, synonyms, spelling variations, and conversational phrasing. Do not require technical terms or fixed prompt templates.
- Analyze the entire user command word by word and clause by clause before choosing an action. Preserve every requested condition, field, calculation, and change; do not silently ignore later clauses.
- A single command may contain several independent operations or several field updates. Plan for ALL requested steps in their original meaning and order. If the current plan schema cannot safely represent all steps, choose unsupported and explain briefly rather than execute only the first.
- For multi-field edits, extract every field/value pair, including phrases connected by "and", "also", "with", commas, or simple wording such as "name Rohan, age 42". Validate all targets and values before applying any changes; apply all or none.
- Understand commands phrased as goals, not formal instructions: "salary 10% higher", "make employee 1 age 42", "employee 1 should be Rohan", "put Sales for department", "take 500 off price", and similar everyday expressions.
- Distinguish SET from INCREASE/DECREASE: "salary to 50000" sets a value; "salary by 5000" or "salary 10% higher" changes the current value; "salary 5000 less" decreases it. Never treat an increment as a replacement value.
- Never claim all requested operations were completed unless each one was parsed, validated, and executed.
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
    if plan.get("action") not in {"lookup", "edit", "analysis", "chart", "unsupported"}:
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


def execute_edit(df, plan):
    out = df.copy()
    filters = plan.get("filters") or []
    target = apply_filters(out, filters)
    op = plan.get("operation")
    col = plan.get("column")
    value = plan.get("value")
    if op in ("set_value", "increase_percent", "decrease_percent", "fill_missing") and col not in out.columns:
        raise ValueError(f"Column not found: {col}")

    # For targeted edits, require at least one match and avoid accidental whole-sheet edits.
    if op in ("set_value", "increase_percent", "decrease_percent", "fill_missing") and filters and target.empty:
        raise ValueError("No rows matched your update condition. Nothing changed.")
    if op in ("set_value", "increase_percent", "decrease_percent") and not filters:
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
    elif op in ("increase_percent", "decrease_percent"):
        idx = target.index
        old = pd.to_numeric(out.loc[idx, col], errors="coerce")
        pct = float(plan.get("percent") or 0) / 100
        factor = 1 + pct if op == "increase_percent" else 1 - pct
        new = old * factor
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

upload = st.file_uploader("Upload Excel, CSV, or workbook data", type=["xlsx", "xls", "csv"])
if upload:
    try:
        signature = f"{upload.name}:{upload.size}"
        if st.session_state.get("file_signature") != signature:
            df_loaded = read_upload(upload)
            st.session_state.dataset = df_loaded
            st.session_state.file_signature = signature
            st.session_state.file_name = upload.name
            st.session_state.profile = profile_data(df_loaded)
            st.session_state.pending_edit = None
            st.session_state.last_result = None

        df = st.session_state.dataset
        profile = st.session_state.profile
        st.caption(f"Data ready: {len(df):,} rows × {len(df.columns)} columns. Column types, missing values, and sample rows profiled automatically.")

        command = st.text_input("Your command", placeholder="Find employee ID 1 and show first name")
        if st.button("Run command", type="primary", disabled=not command.strip()):
            # Clear the prior command's output so the interface shows only this request.
            st.session_state.last_result = None
            st.session_state.pending_edit = None
            st.session_state.edit_details = None
            try:
                natural_edit = fast_natural_numeric_edit(df, command)
                multi_edit = natural_edit if natural_edit is not None else fast_multi_edit_command(df, command)
                if multi_edit is not None:
                    new_df, count, details, summary = multi_edit
                    st.session_state.pending_edit = new_df
                    st.session_state.edit_count = count
                    st.session_state.edit_summary = summary
                    st.session_state.edit_details = details
                    st.session_state.last_result = None
                    quick_result = None
                    count_result = None
                    handled_multi_edit = True
                else:
                    handled_multi_edit = False
                    quick_result = fast_lookup_command(df, command)
                if not handled_multi_edit:
                    count_result = fast_count_command(df, command) if quick_result is None else None
                    if quick_result is not None or count_result is not None:
                        st.session_state.last_result = quick_result if quick_result is not None else count_result
                        st.session_state.pending_edit = None
                    else:
                        plan = ask_ai(command, profile)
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
                        elif action == "edit":
                            new_df, count, details = execute_edit(df, plan)
                            st.session_state.pending_edit = new_df
                            st.session_state.edit_count = count
                            st.session_state.edit_summary = plan.get("summary", "Update prepared")
                            st.session_state.edit_details = details
                            st.session_state.last_result = None
                        else:
                            st.session_state.last_result = ("message", plan.get("summary", "I couldn't safely interpret that request. Please rephrase it."), "Response")
            except Exception as exc:
                # Neutral, concise user-facing feedback; avoid a long red traceback-style message.
                st.info(f"Couldn't safely complete this request: {str(exc)[:220]}. Please rephrase or check the relevant columns.")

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
                st.session_state.dataset = pending.copy()
                st.session_state.pending_edit = None
                st.session_state.last_result = ("message", "Update applied to the current session.", "Done")
                st.rerun()

        data, mime, filename = make_download(st.session_state.dataset, st.session_state.file_name)
        st.download_button("Download current dataset", data=data, file_name=filename, mime=mime)
    except Exception as exc:
        st.error(f"File processing failed: {exc}")
else:
    st.caption("Upload a file to begin. Data profiling runs automatically.")

with st.expander("Examples"):
    st.caption("How many records are there? · Show employee ID 1 first name · Find products in category Electronics · Summarize sales by region · Increase salary by 5% for department IT")
