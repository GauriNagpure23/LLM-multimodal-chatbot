import sqlite3
import pandas as pd
import tempfile
import os
import re
from sqlalchemy import create_engine, inspect


# ================= NORMALIZATION =================
def normalize_column(col):
    if col is None:
        return "column"

    if not isinstance(col, str):
        col = str(col)

    return re.sub(r'\W+', '_', col.strip().lower())


def normalize_dataframe(df):
    if df is None or not isinstance(df, pd.DataFrame):
        return pd.DataFrame()

    df = df.copy()

    # ✅ FIX: safe column normalization
    df.columns = [normalize_column(c) for c in df.columns]

    for col in df.columns:
        try:
            df[col] = df[col].astype(str).str.strip().str.lower()
            df[col] = pd.to_numeric(df[col], errors="ignore")
        except Exception:
            pass

    return df


# ================= CSV LOADER =================
def load_csv(file, conn, tables):
    try:
        path = file.get("path")
        filename = file.get("filename", "csv_file")

        df = pd.read_csv(path, on_bad_lines="skip")
        df = normalize_dataframe(df)

        table = normalize_column(filename.replace(".csv", ""))

        if df.empty:
            return

        df.to_sql(table, conn, index=False, if_exists="replace")
        tables.append(f"{table} ({', '.join(df.columns)})")

    except Exception as e:
        print("❌ CSV load error:", e)


# ================= EXCEL LOADER =================
def load_excel(file, conn, tables):
    try:
        path = file.get("path")
        filename = file.get("filename", "excel_file")

        sheets = pd.read_excel(path, sheet_name=None)

        for sheet, df in sheets.items():

            if df is None or df.empty:
                continue

            df = normalize_dataframe(df)

            table = normalize_column(f"{filename}_{sheet}")

            df.to_sql(table, conn, index=False, if_exists="replace")
            tables.append(f"{table} ({', '.join(df.columns)})")

    except Exception as e:
        print("❌ Excel load error:", e)


# ================= SQLITE DB LOADER =================
def load_sqlite(file, conn, tables):
    try:
        path = file.get("path")

        source_conn = sqlite3.connect(path)
        cursor = source_conn.cursor()

        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        db_tables = cursor.fetchall()

        for (table_name,) in db_tables:

            try:
                df = pd.read_sql(f"SELECT * FROM {table_name}", source_conn)

                if df is None or df.empty:
                    continue

                df = normalize_dataframe(df)
                table = normalize_column(table_name)

                df.to_sql(table, conn, index=False, if_exists="replace")
                tables.append(f"{table} ({', '.join(df.columns)})")

            except Exception:
                continue

        source_conn.close()

    except Exception as e:
        print("❌ SQLite load error:", e)


# ================= SQL DUMP LOADER =================
def load_sql_dump(file, conn, tables):
    try:
        path = file.get("path")

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            sql_script = f.read()

        if not isinstance(sql_script, str) or not sql_script.strip():
            return

        conn.executescript(sql_script)

        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        db_tables = cursor.fetchall()

        for (table_name,) in db_tables:
            try:
                cursor.execute(f"PRAGMA table_info({table_name})")
                cols = [row[1] for row in cursor.fetchall()]
                tables.append(f"{table_name} ({', '.join(cols)})")
            except Exception:
                continue

    except Exception as e:
        print("❌ SQL dump load error:", e)


# ================= POSTGRES LOADER =================
def load_postgres(conn_str, conn, tables):
    try:
        if not isinstance(conn_str, str):
            return

        engine = create_engine(conn_str)
        inspector = inspect(engine)

        table_names = inspector.get_table_names()

        with engine.connect() as pg_conn:
            for table in table_names:
                try:
                    df = pd.read_sql(f"SELECT * FROM {table}", pg_conn)

                    if df is None or df.empty:
                        continue

                    df = normalize_dataframe(df)

                    df.to_sql(table, conn, index=False, if_exists="replace")
                    tables.append(f"{table} ({', '.join(df.columns)})")

                except Exception:
                    continue

    except Exception as e:
        print("❌ Postgres load error:", e)


# ================= MASTER LOADER =================
def create_universal_database(files, postgres_url=None):

    temp_db = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
    conn = sqlite3.connect(temp_db.name)

    tables = []

    # ✅ FIX: ensure iterable
    if not isinstance(files, list):
        files = []

    for file in files:

        if not isinstance(file, dict):
            continue

        name = str(file.get("filename", "")).lower()

        try:
            if name.endswith(".csv"):
                load_csv(file, conn, tables)

            elif name.endswith((".xls", ".xlsx")):
                load_excel(file, conn, tables)

            elif name.endswith(".db"):
                load_sqlite(file, conn, tables)

            elif name.endswith(".sql"):
                load_sql_dump(file, conn, tables)

        except Exception as e:
            print("❌ File processing error:", e)

    if postgres_url:
        load_postgres(postgres_url, conn, tables)

    conn.close()

    return temp_db.name, tables