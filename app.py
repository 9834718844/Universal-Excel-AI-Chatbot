import io
import json
import re
import os

import pandas as pd
import streamlit as st
import plotly.express as px
from groq import Groq

st.set_page_config(page_title="Universal Excel AI", page_icon="📊", layout="wide")
st.title("📊 Universal Excel AI")
st.caption("Upload a spreadsheet. Ask for an update, insight, or dashboard in plain English.")

# Add GROQ_API_KEY in Streamlit Cloud → App settings → Secrets.
API_KEY = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
MODEL = "llama-3.3-70b-versatile"

def ai_json(prompt, profile):
    if not API_KEY:
        raise RuntimeError("AI is not configured yet. Add GROQ_API_KEY in Streamlit Cloud → App settings → Secrets.")
    client = Groq(api_key=API_KEY)
    instructions = f"""
You are an assistant for spreadsheet analysis and safe edits.
Dataset profile: {json.dumps(profile, default=str)}
Return ONLY valid JSON with:
intent (edit|insight|chart|unsupported), summary (short), operation
(set_value|increase_percent|decrease_percent|filter|sort|add_formula|rename_column|drop_column|remove_duplicates|fill_missing|none),
column, value, percent, filter_column, filter_operator (equals|contains|greater_than|less_than|not_equals),
filter_value, ascending (boolean), new_column, formula (sum|difference|product|profit|margin_percent),
formula_columns (array), chart_type (bar|line|scatter|pie|histogram), chart_x, chart_y,
insight_request.
Use exact columns only. If ambiguous, choose unsupported and explain.
"""
    result = client.chat.completions.create(
        model=MODEL,
        messages=[{"role":"system","content":instructions},{"role":"user","content":prompt}],
        temperature=0,
        response_format={"type":"json_object"}
    )
    return json.loads(result.choices[0].message.content)

def profile_data(df):
    nums = list(df.select_dtypes(include="number").columns)
    cats = [c for c in df.columns if c not in nums]
    return {
        "rows":len(df), "columns":list(map(str,df.columns)),
        "numeric_columns":nums, "categorical_columns":cats,
        "missing":{str(c):int(v) for c,v in df.isna().sum().items()},
        "sample":df.head(3).to_dict(orient="records")
    }

def apply_edit(df, p):
    out=df.copy()
    op=p.get("operation"); c=p.get("column"); val=p.get("value")
    affected=0
    if op=="set_value":
        if c not in out: raise ValueError("Column not found.")
        mask=pd.Series(True,index=out.index)
        fc=p.get("filter_column")
        if fc and fc in out:
            mask=out[fc].astype(str).str.contains(str(p.get("filter_value","")),case=False,na=False)
        out.loc[mask,c]=val; affected=int(mask.sum())
    elif op in ("increase_percent","decrease_percent"):
        if c not in out: raise ValueError("Column not found.")
        s=pd.to_numeric(out[c],errors="coerce"); pct=float(p.get("percent") or 0)/100
        out[c]=s*(1+pct if op=="increase_percent" else 1-pct); affected=int(s.notna().sum())
    elif op=="filter":
        c=p.get("filter_column") or c
        if c not in out: raise ValueError("Filter column not found.")
        v=p.get("filter_value"); how=p.get("filter_operator","equals"); s=out[c]
        if how=="equals": m=s.astype(str).str.lower()==str(v).lower()
        elif how=="not_equals": m=s.astype(str).str.lower()!=str(v).lower()
        elif how=="contains": m=s.astype(str).str.contains(str(v),case=False,na=False)
        elif how=="greater_than": m=pd.to_numeric(s,errors="coerce")>float(v)
        elif how=="less_than": m=pd.to_numeric(s,errors="coerce")<float(v)
        else: raise ValueError("Unsupported filter condition.")
        affected=int((~m).sum()); out=out[m]
    elif op=="sort":
        if c not in out: raise ValueError("Sort column not found.")
        out=out.sort_values(c,ascending=bool(p.get("ascending",True))); affected=len(out)
    elif op=="rename_column":
        n=p.get("new_column")
        if c not in out or not n: raise ValueError("Column/name missing.")
        out=out.rename(columns={c:str(n)}); affected=len(out)
    elif op=="drop_column":
        if c not in out: raise ValueError("Column not found.")
        out=out.drop(columns=[c]); affected=len(out)
    elif op=="remove_duplicates":
        affected=len(out)-len(out.drop_duplicates()); out=out.drop_duplicates()
    elif op=="fill_missing":
        if c not in out: raise ValueError("Column not found.")
        affected=int(out[c].isna().sum()); out[c]=out[c].fillna(val)
    elif op=="add_formula":
        n=p.get("new_column"); cols=p.get("formula_columns") or []
        if not n or len(cols)<2 or any(x not in out for x in cols): raise ValueError("Need a new column and two valid source columns.")
        a,b=[pd.to_numeric(out[x],errors="coerce") for x in cols[:2]]
        f=p.get("formula")
        if f in ("sum","profit"): out[n]=a+b if f=="sum" else a-b
        elif f=="difference": out[n]=a-b
        elif f=="product": out[n]=a*b
        elif f=="margin_percent": out[n]=(a-b)/a.replace(0,pd.NA)*100
        else: raise ValueError("Unsupported formula.")
        affected=len(out)
    else: raise ValueError("I couldn't safely translate that into a supported spreadsheet edit. Try a clearer command.")
    return out,affected

def excel_bytes(df, original_name):
    bio=io.BytesIO()
    if original_name.lower().endswith(".csv"):
        df.to_csv(bio,index=False); return bio.getvalue(),"text/csv","updated_data.csv"
    with pd.ExcelWriter(bio,engine="openpyxl") as w:
        df.to_excel(w,index=False,sheet_name="Updated Data")
    return bio.getvalue(),"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet","updated_data.xlsx"

upload=st.file_uploader("Upload Excel or CSV",type=["xlsx","xls","csv"])
if upload:
    try:
        if upload.name.lower().endswith(".csv"):
            original=pd.read_csv(upload)
        else:
            book=pd.ExcelFile(upload)
            sheet=st.selectbox("Worksheet",book.sheet_names)
            original=pd.read_excel(book,sheet_name=sheet)
        if original.empty: st.warning("This sheet has no data rows.")
        else:
            if "dataset_key" not in st.session_state or st.session_state.dataset_key != upload.name+str(upload.size):
                st.session_state.data=original.copy()
                st.session_state.dataset_key=upload.name+str(upload.size)
                st.session_state.command_result=None
            df=st.session_state.data
            prof=profile_data(df)

            # Compact dashboard: only key dataset stats are prominent.
            c1,c2,c3=st.columns(3)
            c1.metric("Records",f"{len(df):,}")
            c2.metric("Fields",len(df.columns))
            c3.metric("Missing cells",sum(prof["missing"].values()))
            st.caption("Data type is inferred from column names and sample values when you ask the AI. No dataset is changed until you preview and apply an edit.")

            with st.expander("Preview data / columns"):
                st.write("**Columns:**",", ".join(map(str,df.columns)))
                st.dataframe(df.head(20),use_container_width=True)

            command=st.text_input("What would you like to do?",placeholder="Show IT department employees | Calculate profit | Increase price by 5% | Create a sales dashboard")
            if st.button("Run command",type="primary") and command.strip():
                try:
                    p=ai_json(command,prof)
                    st.session_state.command_result={"plan":p,"prompt":command}
                    st.session_state.pending_data=None
                    if p.get("intent")=="edit" and p.get("operation") not in ("none",None):
                        changed,n=apply_edit(df,p)
                        st.session_state.pending_data=changed
                        st.session_state.pending_count=n
                    elif p.get("intent") in ("insight","chart"):
                        st.session_state.pending_data=None
                    else:
                        st.warning(p.get("summary","Please make your command more specific."))
                except Exception as e: st.error(str(e))

            result=st.session_state.get("command_result")
            if result:
                p=result["plan"]
                st.subheader("Result")
                st.write(p.get("summary","Completed command."))
                if st.session_state.get("pending_data") is not None:
                    newdf=st.session_state.pending_data
                    st.info(f"Preview ready • {st.session_state.pending_count:,} affected records")
                    st.dataframe(newdf.head(30),use_container_width=True)
                    if st.button("Apply changes"):
                        st.session_state.data=newdf.copy()
                        st.session_state.pending_data=None
                        st.success("Changes applied to the current session.")
                        st.rerun()
                elif p.get("intent")=="insight":
                    nums=df.select_dtypes(include="number")
                    if not nums.empty:
                        st.dataframe(nums.describe().T.round(2),use_container_width=True)
                    st.write("**AI summary:**")
                    st.write(p.get("insight_request") or p.get("summary"))
                elif p.get("intent")=="chart":
                    x,y=p.get("chart_x"),p.get("chart_y")
                    if y in df.columns:
                        if p.get("chart_type")=="histogram":
                            fig=px.histogram(df,x=y,title=p.get("summary","Data distribution"))
                        elif x in df.columns:
                            fig=px.scatter(df,x=x,y=y) if p.get("chart_type")=="scatter" else px.line(df,x=x,y=y) if p.get("chart_type")=="line" else px.bar(df,x=x,y=y)
                        else: fig=px.histogram(df,x=y)
                        st.plotly_chart(fig,use_container_width=True)
                    else: st.warning("Try specifying the chart columns, e.g. 'bar chart of sales by region'.")
            st.divider()
            data,mime,name=excel_bytes(st.session_state.data,upload.name)
            st.download_button("Download current Excel/CSV",data=data,file_name=name,mime=mime)
    except Exception as e:
        st.error(f"Could not read this file: {e}")
else:
    st.info("Upload a spreadsheet to begin. The dashboard will show a short summary, and detailed data stays inside the expandable preview.")
