import sqlite3

conn = sqlite3.connect("data/tataplay.db")

query = """
SELECT
    s.subscriber_id,
    s.tenure_months,
    COALESCE(
        SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END),
        0
    ) AS n_failed_6m
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND date(r.recharge_date) <= date('2026-03-31')
WHERE s.subscriber_id = 'TP00798'
GROUP BY s.subscriber_id, s.tenure_months
"""

result = conn.execute(query).fetchall()

print("Database query result:")
print(result)

conn.close()
