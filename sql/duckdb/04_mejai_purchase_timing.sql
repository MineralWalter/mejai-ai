WITH lifecycles AS (
    SELECT match_id, participant_id, status,
        purchase_timestamp / 60000.0 AS purchase_minute,
        CASE
            WHEN purchase_timestamp < 600000 THEN '00-10 min'
            WHEN purchase_timestamp < 1200000 THEN '10-20 min'
            WHEN purchase_timestamp < 1800000 THEN '20-30 min'
            WHEN purchase_timestamp < 2400000 THEN '30-40 min'
            ELSE '40+ min'
        END AS time_bucket,
        CASE
            WHEN purchase_timestamp < 600000 THEN 1
            WHEN purchase_timestamp < 1200000 THEN 2
            WHEN purchase_timestamp < 1800000 THEN 3
            WHEN purchase_timestamp < 2400000 THEN 4
            ELSE 5
        END AS bucket_order
    FROM read_json_auto('data/analysis/mejai_purchase_lifecycles.json')
)
SELECT time_bucket, status, COUNT(*) AS purchase_episodes,
       COUNT(DISTINCT match_id) AS unique_matches,
       ROUND(AVG(purchase_minute), 2) AS average_purchase_minute
FROM lifecycles
GROUP BY time_bucket, bucket_order, status
ORDER BY bucket_order, status;