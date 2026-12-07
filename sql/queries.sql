
-- QUERY 1: Revenue by Plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;

-- ==========================================
-- QUERY 2: Subscribers Who Never Successfully Recharged
-- ==========================================

SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months,
    s.plan_id
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- ==========================================
-- QUERY 3: Rank Subscribers Within Each City
-- ==========================================

WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_successful_recharge
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY
        s.subscriber_id,
        s.city
)

SELECT
    subscriber_id,
    city,
    total_successful_recharge,

    RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge DESC
    ) AS rank_position,

    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge DESC
    ) AS dense_rank_position,

    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge DESC, subscriber_id
    ) AS row_number_position

FROM subscriber_totals
ORDER BY
    city,
    rank_position,
    subscriber_id;

-- QUERY 3 VERIFICATION: Count top-ranked subscribers in each city

WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_recharge
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked AS (
    SELECT
        subscriber_id,
        city,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total_recharge DESC
        ) AS rank_position,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total_recharge DESC, subscriber_id
        ) AS row_number_position
    FROM subscriber_totals
)
SELECT
    city,
    SUM(CASE WHEN rank_position = 1 THEN 1 ELSE 0 END)
        AS rank_1_count,
    SUM(CASE WHEN row_number_position = 1 THEN 1 ELSE 0 END)
        AS row_number_1_count
FROM ranked
GROUP BY city
ORDER BY city;

-- QUERY 3 VERIFICATION: Kolkata Top Four

WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_recharge
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
      AND s.city = 'Kolkata'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    total_recharge,
    RANK() OVER (ORDER BY total_recharge DESC) AS rank_position,
    DENSE_RANK() OVER (ORDER BY total_recharge DESC) AS dense_rank_position,
    ROW_NUMBER() OVER (
        ORDER BY total_recharge DESC, subscriber_id
    ) AS row_number_position
FROM subscriber_totals
ORDER BY total_recharge DESC, subscriber_id
LIMIT 4;

-- ==========================================
-- QUERY 4: Running Total for Subscriber TP00010
-- ==========================================

SELECT
    subscriber_id,
    recharge_date,
    recharge_id,
    amount_inr,

    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total

FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'

ORDER BY recharge_date, recharge_id;