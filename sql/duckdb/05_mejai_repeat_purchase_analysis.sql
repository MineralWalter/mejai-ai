WITH sequenced AS (
    SELECT match_id, participant_id, purchase_timestamp, status,
        ROW_NUMBER() OVER (
            PARTITION BY match_id, participant_id
            ORDER BY purchase_timestamp
        ) AS purchase_number
    FROM read_json_auto('data/analysis/mejai_purchase_lifecycles.json')
)
SELECT purchase_number, status,
       COUNT(*) AS purchase_episodes,
       COUNT(DISTINCT match_id) AS unique_matches,
       ROUND(AVG(purchase_timestamp) / 60000.0, 2) AS average_purchase_minute
FROM sequenced
GROUP BY purchase_number, status
ORDER BY purchase_number, status;