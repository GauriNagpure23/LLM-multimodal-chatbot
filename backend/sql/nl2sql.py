# backend/sql/nl2sql.py
"""
nl2sql.py — NL2SQL engine with full session chat memory, accurate schema
analysis, complex query support (JOINs, AVG, aggregates), and graph
generation.

Graph files are saved to: graphs/<user_id>/<session_id>/<query_hash>.png

FIXES in this version
---------------------
- FutureWarning fixed: pd.to_numeric(errors="ignore") replaced with
  try/except (deprecated in pandas >= 2.1, will error in 3.0).
- Robust LLM error handling: if generate_chat_response returns an error
  string (e.g. "GROQ_API_KEY not set."), _safe_llm returns "" so
  callers degrade gracefully instead of passing garbage to _clean_sql.
- _clean_sql now also strips leading/trailing whitespace more aggressively.
- FIX: Removed dependency on 'tabulate' package. df.to_markdown() replaced
  with a custom _df_to_table() helper that uses only stdlib/pandas.
"""

import sqlite3
import pandas as pd
import tempfile
import re
import os
import json
import hashlib
from typing import List, Dict, Any, Optional
from datetime import datetime

from backend.llm.groq_client import generate_chat_response
from backend.core.chat_history_manager import get_file_memory, get_chat_history

MAX_HISTORY = 20

# ── Graph output directory ────────────────────────────────────────────────────

def _project_root() -> str:
    current = os.path.abspath(os.path.dirname(__file__))
    for _ in range(10):
        if os.path.exists(os.path.join(current, "database")) and \
           os.path.exists(os.path.join(current, "backend")):
            return current
        current = os.path.dirname(current)
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

GRAPHS_BASE = os.path.join(_project_root(), "graphs")
os.makedirs(GRAPHS_BASE, exist_ok=True)

def _graph_dir(user_id: str, session_id: str) -> str:
    d = os.path.join(GRAPHS_BASE, str(user_id), str(session_id))
    os.makedirs(d, exist_ok=True)
    return d

# ── Table formatter (replaces df.to_markdown() / tabulate dependency) ─────────

def _df_to_table(df: pd.DataFrame) -> str:
    """
    Convert a DataFrame to a plain-text pipe table without requiring tabulate.
    Produces output similar to df.to_markdown(index=False).
    """
    if df is None or df.empty:
        return "(no data)"

    cols = [str(c) for c in df.columns]
    rows = [[str(v) for v in row] for row in df.itertuples(index=False, name=None)]

    # Compute column widths
    col_widths = [len(c) for c in cols]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(cell))

    def fmt_row(cells):
        return "| " + " | ".join(c.ljust(col_widths[i]) for i, c in enumerate(cells)) + " |"

    sep = "|-" + "-|-".join("-" * w for w in col_widths) + "-|"

    lines = [fmt_row(cols), sep] + [fmt_row(r) for r in rows]
    return "\n".join(lines)

# ── Data normalization ────────────────────────────────────────────────────────

def _normalize_column(col) -> str:
    if col is None:
        return "column"
    return re.sub(r"\W+", "_", str(col).strip().lower())

def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize a DataFrame for SQL storage.

    FIX: pd.to_numeric(errors='ignore') is deprecated (pandas >= 2.1) and will
    be removed in pandas 3.0. Replaced with an explicit try/except so we get
    the same behaviour (silently skip non-numeric columns) without the warning.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        return pd.DataFrame()

    df = df.copy()
    df.columns = [_normalize_column(c) for c in df.columns]

    for col in df.columns:
        try:
            converted = pd.to_numeric(df[col])
            df[col] = converted
        except (ValueError, TypeError):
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

# ── Temp DB builder ───────────────────────────────────────────────────────────

def create_temp_db(files: List[Dict]) -> tuple:
    """
    Load all session files into a single temp SQLite DB.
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

        # ── Multi-sheet Excel ──────────────────────────────────────────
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
                    sample = df.head(3).to_dict(orient="records")
                    dtypes = {col: str(df[col].dtype) for col in df.columns}
                    tables.append({
                        "table": tname,
                        "columns": list(df.columns),
                        "dtypes": dtypes,
                        "rows": len(df),
                        "sample": sample,
                        "description": f"{tname} ({', '.join(df.columns)})",
                    })
                continue
            except Exception as e:
                print("❌ Excel multi-sheet error:", e)

        # ── Generic (CSV / DB / etc.) ──────────────────────────────────
        df = _load_file_to_df(file_dict)
        if df is None or df.empty:
            continue
        df = _normalize_dataframe(df)

        try:
            df.to_sql(base_name, conn, index=False, if_exists="replace")
            sample = df.head(3).to_dict(orient="records")
            dtypes = {col: str(df[col].dtype) for col in df.columns}
            tables.append({
                "table": base_name,
                "columns": list(df.columns),
                "dtypes": dtypes,
                "rows": len(df),
                "sample": sample,
                "description": f"{base_name} ({', '.join(df.columns)})",
            })
        except Exception as e:
            print("❌ SQL insert error:", e)

    conn.close()
    return temp_db.name, tables

# ── LLM helpers ───────────────────────────────────────────────────────────────

FORBIDDEN_SQL = {"INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE"}

_LLM_ERROR_PREFIXES = (
    "⚠️",
    "Warning",
    "Error",
    "error",
    "GROQ",
    "LLM",
)

def _safe_llm(messages: List[Dict]) -> str:
    """
    Call the LLM and return the response string.

    FIX: If generate_chat_response returns an error indicator string
    (e.g. "GROQ_API_KEY not set."), treat it as an empty response so
    callers degrade gracefully instead of passing garbage to _clean_sql.
    """
    try:
        cleaned = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", "") or "")}
            for m in messages if isinstance(m, dict)
        ]
        result = generate_chat_response(cleaned) or ""
        stripped = result.strip()
        if any(stripped.startswith(p) for p in _LLM_ERROR_PREFIXES):
            print(f"⚠️ LLM returned an error string: {stripped[:80]}")
            return ""
        return stripped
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
        sql += " LIMIT 200"
    match = re.search(r"(SELECT|WITH)\s.+", sql, re.IGNORECASE | re.DOTALL)
    return match.group(0).strip() if match else ""

# ── SQL generation ────────────────────────────────────────────────────────────

def generate_sql(
    query: str,
    tables_info: List[Dict],
    chat_history: List[Dict] = None,
) -> str:
    """
    Generate accurate SQLite SQL including JOINs, aggregates, window functions.
    Uses rich schema (column types + sample data) to prevent hallucination.
    """
    schema_parts = []
    for t in tables_info:
        table_name = t.get("table", t.get("description", "").split(" (")[0])
        columns = t.get("columns", [])
        dtypes = t.get("dtypes", {})
        sample = t.get("sample", [])
        rows = t.get("rows", "?")
        schema_parts.append(f"\nTable: {table_name}")
        schema_parts.append(f"  Row count: {rows}")
        col_details = [f"  {col} ({dtypes.get(col, 'text')})" for col in columns]
        schema_parts.append("  Columns:\n" + "\n".join(col_details))
        if sample:
            schema_parts.append(f"  Sample rows (first 2): {sample[:2]}")
    schema = "\n".join(schema_parts)

    join_hints = ""
    if len(tables_info) > 1:
        all_cols: Dict[str, list] = {}
        for t in tables_info:
            for c in t.get("columns", []):
                all_cols.setdefault(c, []).append(t.get("table", ""))
        shared = {c: tbls for c, tbls in all_cols.items() if len(tbls) > 1}
        if shared:
            join_hints = "\nPossible JOIN keys (appear in multiple tables):\n"
            for c, tbls in shared.items():
                join_hints += f"  {c}: {', '.join(tbls)}\n"

    history_text = ""
    if chat_history:
        recent = chat_history[-MAX_HISTORY:]
        history_text = "\n".join(
            f"{m['role'].title()}: {m['content']}"
            for m in recent if m.get("content")
        )
    history_section = (
        f"\nConversation context (for follow-up questions):\n{history_text}\n"
        if history_text else ""
    )

    prompt = f"""You are an expert SQLite SQL generator.

EXACT table schema (use ONLY these exact table and column names):

{schema}

{join_hints}

{history_section}

Rules:
1. ONLY generate SELECT queries — never INSERT/UPDATE/DELETE/DROP
2. Use EXACT column and table names from the schema above — NEVER invent names
3. Always include FROM clause with exact table name
4. For aggregations: always use GROUP BY when needed
5. For averages: use ROUND(AVG(col), 2) for readability
6. Add LIMIT 200 unless the query uses GROUP BY
7. For follow-up questions: use conversation context
8. If multiple tables, use proper JOINs with ON clause
9. For string comparisons use LOWER() and LIKE for flexibility

Return ONLY the raw SQL query — no explanation, no markdown, no comments.

Question: {query}"""

    raw = _safe_llm([{"role": "user", "content": prompt}])
    return _clean_sql(raw)

def _retry_sql(
    query: str,
    tables_info: List[Dict],
    error_msg: str,
    bad_sql: str,
) -> str:
    schema_parts = []
    for t in tables_info:
        desc = t.get("description") or f"{t.get('table', 'unknown')} ({', '.join(t.get('columns', []))})"
        schema_parts.append(desc)
    schema = "\n".join(schema_parts)

    prompt = f"""The SQL query failed with error: {error_msg}

Failed SQL:
{bad_sql}

Schema (EXACT column names — use ONLY these):
{schema}

Original question: {query}

Rewrite the SQL to fix the error. Common issues:
- Wrong column names → use only exact names in schema
- Missing FROM clause → add it
- Ambiguous column names in JOINs → prefix with table name
- SQLite doesn't support FULL OUTER JOIN → use LEFT JOIN + UNION
- Division by zero → use NULLIF(divisor, 0)
- String comparisons → use LOWER() and LIKE

Return ONLY the corrected SQL query."""

    raw = _safe_llm([{"role": "user", "content": prompt}])
    return _clean_sql(raw)

# ── SQL execution ─────────────────────────────────────────────────────────────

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

# ── Answer generation ─────────────────────────────────────────────────────────

def generate_answer(
    query: str,
    rows,
    columns,
    chat_history: List[Dict] = None,
) -> str:
    if not rows:
        return "No results found in your uploaded data for this query."

    df = pd.DataFrame(rows, columns=columns)

    if len(df) == 1 and len(columns) == 1:
        val = df.iloc[0, 0]
        return f"The answer is **{val}**."

    history_text = ""
    if chat_history:
        recent = chat_history[-6:]
        history_text = "\n".join(
            f"{m['role'].title()}: {m['content']}"
            for m in recent if m.get("content")
        )
    history_section = f"\nConversation context:\n{history_text}\n" if history_text else ""

    # FIX: Use _df_to_table() instead of df.to_markdown() to avoid
    # requiring the 'tabulate' package.
    preview = df.head(20)
    if len(df) <= 50:
        data_str = _df_to_table(preview)
    else:
        data_str = f"[{len(df)} rows returned — showing first 20]\n" + _df_to_table(preview)

    prompt = f"""Given this query: "{query}"

{history_section}

Result ({len(rows)} rows):

{data_str}

Provide a clear, concise natural language answer (2-4 sentences).
Mention specific numbers, totals, or trends from the data.
If the result is a ranking or comparison, highlight the top/bottom values."""

    answer = _safe_llm([{"role": "user", "content": prompt}])
    return answer or f"Found {len(rows)} result(s)."

def generate_summary(rows, columns) -> str:
    if not rows:
        return "No data to summarize."
    df = pd.DataFrame(rows, columns=columns)
    prompt = f"""Analyze this data and provide exactly 3 bullet-point insights.
Each insight must mention specific numbers, percentages, or trends.

Columns: {list(columns)}
Data (first 20 rows): {df.head(20).to_dict(orient='records')}

Return exactly 3 bullet points starting with •"""
    return _safe_llm([{"role": "user", "content": prompt}])

# ── Graph generation ──────────────────────────────────────────────────────────

def _choose_graph_type(df: pd.DataFrame, query: str) -> str:
    if df is None or df.empty or len(df.columns) < 2:
        return "none"
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        return "none"
    q_lower = query.lower()
    if any(w in q_lower for w in ["proportion", "share", "percent", "distribution", "breakdown"]):
        if len(df) <= 10:
            return "pie"
    col_names = " ".join(df.columns).lower()
    if any(w in col_names for w in ["year", "month", "date", "time", "day", "week", "quarter"]):
        return "line"
    if any(w in q_lower for w in ["trend", "over time", "monthly", "yearly", "daily", "growth"]):
        return "line"
    if len(df) <= 7 and any(w in q_lower for w in ["count", "total", "how many", "by category", "by type"]):
        return "pie"
    return "bar"

def generate_graph(
    rows,
    columns,
    query: str,
    user_id: str,
    session_id: str,
    query_id: str = None,
) -> Optional[str]:
    if not rows or not columns:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print("matplotlib not installed — skipping graph generation")
        return None

    df = pd.DataFrame(rows, columns=columns)
    graph_type = _choose_graph_type(df, query)
    if graph_type == "none":
        return None

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        return None
    non_numeric = [c for c in df.columns if c not in numeric_cols]
    label_col = non_numeric[0] if non_numeric else df.columns[0]
    value_col = numeric_cols[0]

    if len(df) > 20 and graph_type in ("bar", "pie"):
        df = df.head(20)

    if not query_id:
        query_id = hashlib.md5(query.encode()).hexdigest()[:10]

    graph_dir = _graph_dir(user_id, session_id)
    graph_path = os.path.join(graph_dir, f"{query_id}_{graph_type}.png")

    try:
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#16213e")

        colors = [
            "#6366f1", "#f472b6", "#60a5fa", "#34d399", "#fbbf24",
            "#f87171", "#a78bfa", "#2dd4bf", "#fb923c", "#e879f9",
        ]

        if graph_type == "bar":
            labels = df[label_col].astype(str)
            values = df[value_col]
            bar_colors = colors[:len(labels)]
            bars = ax.bar(range(len(labels)), values, color=bar_colors,
                          edgecolor="white", linewidth=0.5)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9, color="white")
            ax.bar_label(bars, fmt="%.1f", padding=3, color="white", fontsize=8)
            ax.set_ylabel(value_col.replace("_", " ").title(), color="white")

        elif graph_type == "line":
            labels = df[label_col].astype(str)
            values = df[value_col]
            ax.plot(range(len(labels)), values, color="#6366f1", linewidth=2.5,
                    marker="o", markersize=6, markerfacecolor="#f472b6")
            ax.fill_between(range(len(labels)), values, alpha=0.15, color="#6366f1")
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9, color="white")
            ax.set_ylabel(value_col.replace("_", " ").title(), color="white")

        elif graph_type == "pie":
            labels = df[label_col].astype(str).tolist()
            values = df[value_col].tolist()
            pie_colors = colors[:len(labels)]
            wedges, texts, autotexts = ax.pie(
                values, labels=labels, colors=pie_colors,
                autopct="%1.1f%%", startangle=140,
                wedgeprops=dict(edgecolor="white", linewidth=0.8),
            )
            for text in texts:
                text.set_color("white")
                text.set_fontsize(9)
            for at in autotexts:
                at.set_color("white")
                at.set_fontsize(8)

        title_text = query[:70] + ("…" if len(query) > 70 else "")
        ax.set_title(title_text, color="white", fontsize=11, pad=15, wrap=True)
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444466")

        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{x:,.0f}" if x >= 1000 else f"{x:.2f}" if isinstance(x, float) else str(int(x))
        ))

        plt.tight_layout()
        plt.savefig(graph_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"✅ Graph saved: {graph_path}")
        return graph_path

    except Exception as e:
        print(f"❌ Graph generation error: {e}")
        try:
            plt.close("all")
        except Exception:
            pass
        return None

# ── Session-level summarize ───────────────────────────────────────────────────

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

Data sample: {df.head(10).to_dict(orient='records')}

Provide:
1. What this data represents
2. Key statistics (totals, averages, ranges if numeric)
3. 2-3 notable patterns or insights"""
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

# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_nl2sql_pipeline(
    query: str,
    session_id: str,
    user_id: str,
    chat_history: List[Dict] = None,
    generate_graph_flag: bool = False,
) -> Dict:
    """Full NL2SQL pipeline."""
    files = get_file_memory(session_id, user_id)
    if not files:
        return {"answer": "⚠️ Please upload a CSV or Excel file first."}

    db_path, tables_info = create_temp_db(files)
    if not tables_info:
        return {"answer": "⚠️ No valid structured data found. Upload a CSV or Excel file."}

    if chat_history is None:
        chat_history = get_chat_history(session_id, user_id)

    sql = generate_sql(query, tables_info, chat_history=chat_history)
    if not sql:
        try:
            os.remove(db_path)
        except Exception:
            pass
        return {
            "answer": (
                "⚠️ Could not generate a valid SQL query for your question. "
                "Please check your GROQ_API_KEY is set correctly in the .env file, "
                "or try rephrasing your question."
            ),
            "sql": "",
        }

    results = execute_sql(sql, db_path)

    # Retry on SQL execution error
    if results.get("error"):
        sql = _retry_sql(query, tables_info, results["error"], sql)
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

    # Graph generation (only if explicitly requested)
    graph_path = None
    graph_rel_path = None
    if rows and columns and generate_graph_flag:
        query_id = hashlib.md5((query + session_id).encode()).hexdigest()[:10]
        graph_path = generate_graph(rows, columns, query, user_id, session_id, query_id)
        if graph_path:
            graph_rel_path = os.path.relpath(graph_path, _project_root())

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
        "graph_path": graph_rel_path,
        "can_graph": _can_graph(rows, columns),
    }

def _can_graph(rows, columns) -> bool:
    if not rows or not columns or len(columns) < 2:
        return False
    df = pd.DataFrame(rows, columns=columns)
    numeric = df.select_dtypes(include="number").columns.tolist()
    return len(numeric) >= 1 and len(df) >= 2

# ── Aliases ───────────────────────────────────────────────────────────────────

def generate_sql_response(query: str, session_id: str, user_id: str):
    return run_nl2sql_pipeline(query, session_id, user_id)