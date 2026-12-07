
import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"

# Read SQL queries from the file
sql_text = SQL_PATH.read_text(encoding="utf-8")

# Connect to SQLite database
connection = sqlite3.connect(DB_PATH)

# Execute each query and display its result
queries = [q.strip() for q in sql_text.split(";") if q.strip()]

for i, query in enumerate(queries, start=1):
    print(f"\n========== QUERY {i} RESULT ==========")

    result = pd.read_sql_query(query, connection)
    print(result.to_string(index=False))

connection.close()
