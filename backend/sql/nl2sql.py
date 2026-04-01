"""
nl2sql.py — NL2SQL engine with full session chat memory + accurate schema analysis.
"""

import sqlite3
import pandas as pd
import tempfile
import re
import os
from typing import List, Dict, Any, Optional

from backend.llm.groq_client import generate_chat_response
from backend.core.chat_history_manager import get_file_memory, get_chat_history

MAX_HISTORY = 20  # full history for follow-up questions


# ── Data normalization ─────────────────────────────────────────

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
            conn = sqlite3.connect(path)
            tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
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


# ── Temp DB builder ────────────────────────────────────────────

def create_temp_db(files: List[Dict]) -> tuple:
    """
    Load all files into a single temp SQLite DB.
    Returns (db_path, detailed_tables_info_list).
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
                    # Include sample data in schema description for better LLM understanding
                    sample = df.head(3).to_dict(orient="records")
                    tables.append({
                        "table": tname,
                        "columns": list(df.columns),
                        "rows": len(df),
                        "sample": sample,
                        "description": f"{tname} ({', '.join(df.columns)})"
                    })
                continue
            except Exception as e:
                print("❌ Excel multi-sheet error:", e)

        df = _load_file_to_df(file_dict)
        if df is None or df.empty:
            continue
        df = _normalize_dataframe(df)
        try:
            df.to_sql(base_name, conn, index=False, if_exists="replace")
            sample = df.head(3).to_dict(orient="records")
            tables.append({
                "table": base_name,
                "columns": list(df.columns),
                "rows": len(df),
                "sample": sample,
                "description": f"{base_name} ({', '.join(df.columns)})"
            })
        except Exception as e:
            print("❌ SQL insert error:", e)

    conn.close()
    return temp_db.name, tables


# ── LLM helpers ────────────────────────────────────────────────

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


# ── SQL generation with full schema + history ─────────────────

def generate_sql(query: str, tables_info: List[Dict], chat_history: List[Dict] = None) -> str:
    """
    Generate SQL using full table schema (columns + sample data) + chat history.
    This prevents hallucination of column names.
    """
    # Build rich schema description
    schema_parts = []
    for t in tables_info:
        table_name = t.get("table", t.get("description", "").split(" (")[0])
        columns = t.get("columns", [])
        sample = t.get("sample", [])
        rows = t.get("rows", "?")

        schema_parts.append(f"Table: {table_name}")
        schema_parts.append(f"  Columns: {', '.join(str(c) for c in columns)}")
        schema_parts.append(f"  Row count: {rows}")
        if sample:
            schema_parts.append(f"  Sample data: {sample[:2]}")

    schema = "\n".join(schema_parts)

    # Include recent history for context (follow-up question support)
    history_text = ""
    if chat_history:
        recent = chat_history[-MAX_HISTORY:]
        history_text = "\n".join(
            f"{m['role'].title()}: {m['content']}" for m in recent
            if m.get("content")
        )

    history_section = f"\nRecent conversation (for context on follow-up questions):\n{history_text}\n" if history_text else ""

    prompt = f"""You are an expert SQLite SQL generator.

EXACT table schema (use ONLY these exact column names):

{schema}
{history_section}
Rules:
- ONLY generate SELECT queries
- Use EXACT column names from the schema above — DO NOT invent or guess column names
- Always include FROM clause with the exact table name
- Use COUNT, SUM, AVG, MAX, MIN for aggregation
- Add LIMIT 100 if not specified
- For multi-table queries use JOIN with correct column names
- If the question is a follow-up, use conversation history to understand context

Return ONLY the raw SQL query, nothing else.

Question: {query}"""

    raw = _safe_llm([{"role": "user", "content": prompt}])
    return _clean_sql(raw)


def _retry_sql(query: str, tables_info: List[Dict], error_msg: str) -> str:
    schema_parts = []
    for t in tables_info:
        desc = t.get("description") or f"{t.get('table', 'unknown')} ({', '.join(t.get('columns', []))})"
        schema_parts.append(desc)
    schema = "\n".join(schema_parts)

    prompt = f"""The SQL query failed with error: {error_msg}

Schema (EXACT column names):
{schema}

Original question: {query}

Fix the SQL using ONLY the exact column names listed above. Return ONLY the corrected SQL query."""

    raw = _safe_llm([{"role": "user", "content": prompt}])
    return _clean_sql(raw)


# ── SQL execution ──────────────────────────────────────────────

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


# ── Answer generation ──────────────────────────────────────────

def generate_answer(query: str, rows, columns, chat_history: List[Dict] = None) -> str:
    if not rows:
        return "No results found in your uploaded data for this query."

    df = pd.DataFrame(rows, columns=columns)

    if len(df) == 1 and len(columns) == 1:
        val = df.iloc[0, 0]
        return f"The answer is **{val}**."

    if len(df) <= 5:
        data_str = df.to_markdown(index=False)
        history_text = ""
        if chat_history:
            recent = chat_history[-6:]
            history_text = "\n".join(f"{m['role'].title()}: {m['content']}" for m in recent if m.get("content"))

        history_section = f"\nConversation context:\n{history_text}\n" if history_text else ""

        prompt = f"""Given this query: "{query}"
{history_section}
Result:
{data_str}

Provide a brief, clear natural language answer (2-3 sentences max)."""
        answer = _safe_llm([{"role": "user", "content": prompt}])
        return answer or f"Found {len(rows)} result(s)."

    return f"Found **{len(rows)} rows** matching your query."


def generate_summary(rows, columns) -> str:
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
    files = get_file_memory(session_id, user_id)
    if not files:
        return "No files uploaded yet."

    db_path, tables_info = create_temp_db(files)
    if not tables_info:
        return "No structured data found to summarize."

    summaries = []
    conn = sqlite3.connect(db_path)

    for table_info in tables_info:
        table_name = table_info.get("table") or table_info.get("description", "").split(" (")[0]
        try:
            df = pd.read_sql_query(f"SELECT * FROM {table_name} LIMIT 50", conn)
            if df.empty:
                continue
            prompt = f"""Summarize the table '{table_name}' with columns: {list(df.columns)}.

Data sample:
{df.head(10).to_dict(orient='records')}

Provide 2-3 key insights about this data."""
            summary = _safe_llm([{"role": "user", "content": prompt}])
            summaries.append(f"**{table_name}:**\n{summary}")
        except Exception as e:
            print(f"Summary error for {table_name}:", e)

    conn.close()
    try:
        os.remove(db_path)
    except Exception:
        pass
    return "\n\n".join(summaries) if summaries else "Could not generate summary."


# ── Main pipeline ──────────────────────────────────────────────

def run_nl2sql_pipeline(
    query: str,
    session_id: str,
    user_id: str,
    chat_history: List[Dict] = None,
) -> Dict:
    """
    Full NL2SQL pipeline with chat memory for follow-up questions.
    """
    files = get_file_memory(session_id, user_id)
    if not files:
        return {"answer": "⚠️ Please upload a CSV or Excel file first."}

    db_path, tables_info = create_temp_db(files)
    if not tables_info:
        return {"answer": "⚠️ No valid structured data found. Upload a CSV or Excel file."}

    # Load history if not provided
    if chat_history is None:
        chat_history = get_chat_history(session_id, user_id)

    # Generate SQL with full schema + history context
    sql = generate_sql(query, tables_info, chat_history=chat_history)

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
            try:
                os.remove(db_path)
            except Exception:
                pass
            return {
                "answer": f"❌ SQL Error: {results['error']}",
                "sql": sql,
                "rows": [],
                "columns": [],
            }

    rows = results.get("rows", [])
    columns = results.get("columns", [])

    answer = generate_answer(query, rows, columns, chat_history=chat_history)
    summary = generate_summary(rows, columns) if rows else ""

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