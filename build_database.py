
import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CLEAN_DIR = BASE_DIR / "data" / "clean"
DB_PATH = BASE_DIR / "data" / "tataplay.db"

# Connect to the SQLite database
connection = sqlite3.connect(DB_PATH)

# Load cleaned CSV files into SQLite tables
subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
plans = pd.read_csv(CLEAN_DIR / "plans.csv")

subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
recharges.to_sql("recharges", connection, if_exists="replace", index=False)
plans.to_sql("plans", connection, if_exists="replace", index=False)

connection.close()

print("SQLite database created successfully!")
print("Database location:", DB_PATH)
print("Tables created: subscribers, recharges, plans")
# Verify database tables
connection = sqlite3.connect(DB_PATH)

cursor = connection.cursor()
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")

tables = cursor.fetchall()

print("\nDatabase tables:")
for table in tables:
    print(table[0])

connection.close()