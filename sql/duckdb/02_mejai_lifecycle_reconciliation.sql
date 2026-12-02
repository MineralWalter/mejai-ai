WITH eligible AS (
    SELECT match_id
    FROM read_parquet('data/validation/valid_match_manifest.parquet')
    WHERE analysis_eligible = TRUE
),
raw_purchases AS (
    SELECT e.match_id, e.participant_id, e.timestamp AS purchase_timestamp,
           COUNT(*) AS event_count
    FROM events e
    JOIN eligible m USING (match_id)
    WHERE e.event_type = 'ITEM_PURCHASED' AND e.item_id = 3041
    GROUP BY e.match_id, e.participant_id, e.timestamp
),
lifecycles AS (
    SELECT match_id, participant_id, purchase_timestamp,
           COUNT(*) AS lifecycle_count
    FROM read_json_auto('data/analysis/mejai_purchase_lifecycles.json')
    GROUP BY match_id, participant_id, purchase_timestamp
),
comparison AS (
    SELECT event_count, lifecycle_count
    FROM raw_purchases
    FULL OUTER JOIN lifecycles USING (match_id, participant_id, purchase_timestamp)
)
SELECT
    SUM(COALESCE(event_count, 0)) AS raw_purchase_events,
    SUM(COALESCE(lifecycle_count, 0)) AS lifecycle_episodes,
    COUNT(*) FILTER (WHERE event_count IS NOT NULL AND lifecycle_count IS NULL) AS purchases_without_lifecycle,
    COUNT(*) FILTER (WHERE event_count IS NULL AND lifecycle_count IS NOT NULL) AS lifecycles_without_purchase,
    COUNT(*) FILTER (WHERE event_count IS NOT NULL AND lifecycle_count IS NOT NULL
                     AND event_count <> lifecycle_count) AS mismatched_purchase_keys
FROM comparison;