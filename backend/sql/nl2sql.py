"""
nl2sql.py  —  Fast NL2SQL engine with multi-file support + summarization
"""

import sqlite3
import pandas as pd
import tempfile
import re
import os
from typing import List, Dict, Any, Optional

from backend.llm.groq_client import generate_chat_response
from backend.core.chat_history_manager import get_file_memory

# ── Data loading ──────────────────────────────────────────────

def _normalize_column(col) -> str:
    if col is None:
        return "column"
    return re.sub(r"\W+", "_", str(col).strip().lower())


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame):
        return pd.DataFrame()
    df = df.copy()
    df.columns = [_normalize_column(c) for c in df.columns]
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col], errors="ignore")
            if df[col].dtype == object:
                df[col] = df[col].astype(str).str.lower().str.strip()
        except Exception:
            try:
                df[col] = df[col].astype(str).str.lower().str.strip()
            except Exception:
                pass
    return df


def _load_file_to_df(file_dict: Dict) -> Optional[pd.DataFrame]:
    """Load a single file dict into a DataFrame. Supports CSV, XLS, XLSX."""
    try:
        if not isinstance(file_dict, dict):
            return None
        path = file_dict.get("file_path")
        filename = str(file_dict.get("filename", "")).lower()
        if not path or not os.path.exists(path):
            return None

        if filename.endswith(".csv"):
            return pd.read_csv(path, on_bad_lines="skip")
        if filename.endswith((".xlsx", ".xls")):
            return pd.read_excel(path)
        if filename.endswith((".db", ".sqlite")):
            # Expose all tables
            conn = sqlite3.connect(path)
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            if tables:
                dfs = []
                for (t,) in tables:
                    try:
                        dfs.append(pd.read_sql_query(f"SELECT * FROM {t}", conn))
                    except Exception:
                        pass
                conn.close()
                return pd.concat(dfs, ignore_index=True) if dfs else None
            conn.close()
    except Exception as e:
        print("❌ File load error:", e)
    return None

# ── Temp DB builder ───────────────────────────────────────────

def create_temp_db(files: List[Dict]) -> tuple:
    """
    Load all files into a single in-memory/temp SQLite DB.
    Supports multiple files simultaneously.
    Returns (db_path, tables_info_list).
    """
    temp_db = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
    conn = sqlite3.connect(temp_db.name)
    tables = []

    if not isinstance(files, list):
        files = []

    for file_dict in files:
        if not isinstance(file_dict, dict):
            continue

        filename = str(file_dict.get("filename", "unknown")).lower()
        base_name = _normalize_column(os.path.splitext(filename)[0])

        # Handle multi-sheet Excel
        if filename.endswith((".xlsx", ".xls")):
            try:
                path = file_dict.get("file_path")
                sheets = pd.read_excel(path, sheet_name=None)
                for sheet_name, df in sheets.items():
                    if df is None or df.empty:
                        continue
                    df = _normalize_dataframe(df)
                    tname = _normalize_column(f"{base_name}_{sheet_name}")
                    df.to_sql(tname, conn, index=False, if_exists="replace")
                    tables.append(f"{tname} ({', '.join(df.columns)})")
                continue
            except Exception as e:
                print("❌ Excel multi-sheet error:", e)

        df = _load_file_to_df(file_dict)
        if df is None or df.empty:
            continue

        df = _normalize_dataframe(df)
        try:
            df.to_sql(base_name, conn, index=False, if_exists="replace")
            tables.append(f"{base_name} ({', '.join(df.columns)})")
        except Exception as e:
            print("❌ SQL insert error:", e)
            continue

    conn.close()
    return temp_db.name, tables

# ── LLM helpers ───────────────────────────────────────────────

FORBIDDEN_SQL = {"INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE"}


def _safe_llm(messages: List[Dict]) -> str:
    try:
        cleaned = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "user"))
            content = str(m.get("content", "") or "")
            cleaned.append({"role": role, "content": content})
        return generate_chat_response(cleaned) or ""
    except Exception as e:
        print("❌ LLM Error:", e)
        return ""


def _clean_sql(sql: str) -> str:
    if not sql or not isinstance(sql, str):
        return ""
    sql = re.sub(r"```sql|```", "", sql, flags=re.IGNORECASE)
    sql = re.sub(r"--.*", "", sql)
    sql = " ".join(sql.split())
    sql = sql.split(";")[0]
    upper = sql.upper()
    if any(w in upper for w in FORBIDDEN_SQL):
        return ""
    if "SELECT" not in upper and "WITH" not in upper:
        return ""
    if "LIMIT" not in upper:
        sql += " LIMIT 100"
    match = re.search(r"(SELECT|WITH)\s.+", sql, re.IGNORECASE)
    return match.group(0).strip() if match else ""

# ── SQL generation ────────────────────────────────────────────

def generate_sql(query: str, tables_info: List[str]) -> str:
    schema = "\n".join(tables_info) if tables_info else ""
    prompt = f"""You are an expert SQLite SQL generator.

Available tables (name + columns):
{schema}

Rules:
- ONLY generate SELECT queries
- Use EXACT column names from the schema
- DO NOT invent columns
- Always include FROM clause
- Use COUNT, SUM, AVG, MAX, MIN for aggregation questions
- Add LIMIT 100 if not specified
- For multi-table queries use JOIN appropriately

Return ONLY the raw SQL query, nothing else.

Question: {query}"""

    raw = _safe_llm([{"role": "user", "content": prompt}])
    return _clean_sql(raw)


def _retry_sql(query: str, tables_info: List[str], error_msg: str) -> str:
    schema = "\n".join(tables_info)
    prompt = f"""The SQL query failed with this error: {error_msg}

Schema:
{schema}

Original question: {query}

Fix the SQL and return ONLY the corrected SQL query."""

    raw = _safe_llm([{"role": "user", "content": prompt}])
    return _clean_sql(raw)

# ── SQL execution ─────────────────────────────────────────────

def execute_sql(sql: str, db_path: str) -> Dict[str, Any]:
    if not sql:
        return {"error": "No valid SQL generated", "rows": [], "columns": []}
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        columns = [d[0] for d in cursor.description] if cursor.description else []
        conn.close()
        return {"rows": rows, "columns": columns}
    except Exception as e:
        return {"error": str(e), "rows": [], "columns": []}

# ── Answer generation ─────────────────────────────────────────

def generate_answer(query: str, rows, columns) -> str:
    if not rows:
        return "No results found in your uploaded data for this query."

    df = pd.DataFrame(rows, columns=columns)

    # For simple single-value results
    if len(df) == 1 and len(columns) == 1:
        val = df.iloc[0, 0]
        return f"The answer is **{val}**."

    # For small results, describe them
    if len(df) <= 5:
        data_str = df.to_markdown(index=False)
        prompt = f"""Given this query: "{query}"
And this result:
{data_str}

Provide a brief, clear natural language answer (2-3 sentences max)."""
        answer = _safe_llm([{"role": "user", "content": prompt}])
        return answer or f"Found {len(rows)} result(s)."

    return f"Found **{len(rows)} rows** matching your query."


def generate_summary(rows, columns) -> str:
    """Generate data insights for the SQL result."""
    if not rows:
        return "No data to summarize."

    df = pd.DataFrame(rows, columns=columns)
    prompt = f"""Analyze this data and provide exactly 3 bullet-point insights.
Each insight must mention specific numbers or trends.

Columns: {list(columns)}
Data (first 20 rows):
{df.head(20).to_dict(orient='records')}

Return exactly 3 bullet points:"""

    return _safe_llm([{"role": "user", "content": prompt}])


def generate_sql_summary_all(session_id: str, user_id: str) -> str:
    """
    Summarize ALL data loaded in the session — used for the Summarize button in SQL mode.
    """
    files = get_file_memory(session_id, user_id)
    if not files:
        return "No files uploaded yet."

    db_path, tables_info = create_temp_db(files)
    if not tables_info:
        return "No structured data found to summarize."

    summaries = []
    conn = sqlite3.connect(db_path)

    for table_info in tables_info:
        table_name = table_info.split(" (")[0]
        try:
            df = pd.read_sql_query(f"SELECT * FROM {table_name} LIMIT 50", conn)
            if df.empty:
                continue

            prompt = f"""Summarize the table '{table_name}' with these columns: {list(df.columns)}.
Data sample:
{df.head(10).to_dict(orient='records')}

Provide 2-3 key insights about this data."""

            summary = _safe_llm([{"role": "user", "content": prompt}])
            summaries.append(f"**{table_name}:**\n{summary}")
        except Exception as e:
            print(f"Summary error for {table_name}:", e)

    conn.close()
    return "\n\n".join(summaries) if summaries else "Could not generate summary."

# ── Main pipeline ─────────────────────────────────────────────

def run_nl2sql_pipeline(query: str, session_id: str, user_id: str) -> Dict:
    """
    Full NL2SQL pipeline:
    1. Load all files from session memory
    2. Create temp SQLite DB (multi-file)
    3. Generate SQL via LLM
    4. Execute + retry on failure
    5. Generate natural language answer + insights
    """
    files = get_file_memory(session_id, user_id)
    if not files:
        return {"answer": "⚠️ Please upload a CSV or Excel file first."}

    db_path, tables_info = create_temp_db(files)

    if not tables_info:
        return {"answer": "⚠️ No valid structured data found. Upload a CSV or Excel file."}

    # Generate SQL
    sql = generate_sql(query, tables_info)

    if not sql:
        return {
            "answer": "⚠️ Could not generate a valid SQL query for your question.",
            "sql": "",
        }

    # Execute
    results = execute_sql(sql, db_path)

    # Retry on error
    if results.get("error"):
        sql = _retry_sql(query, tables_info, results["error"])
        results = execute_sql(sql, db_path)

    if results.get("error"):
        return {
            "answer": f"❌ SQL Error: {results['error']}",
            "sql": sql,
            "rows": [],
            "columns": [],
        }

    rows = results.get("rows", [])
    columns = results.get("columns", [])
    answer = generate_answer(query, rows, columns)
    summary = generate_summary(rows, columns) if rows else ""

    # Cleanup temp DB
    try:
        os.remove(db_path)
    except Exception:
        pass

    return {
        "answer": answer,
        "sql": sql,
        "rows": rows,
        "columns": columns,
        "summary": summary,
        "mode": "SQL",
        "tables_loaded": len(tables_info),
    }


# Alias
def generate_sql_response(query: str, session_id: str, user_id: str):
    return run_nl2sql_pipeline(query, session_id, user_id)