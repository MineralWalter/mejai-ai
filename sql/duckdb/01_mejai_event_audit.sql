WITH eligible AS (
    SELECT match_id
    FROM read_parquet('data/validation/valid_match_manifest.parquet')
    WHERE analysis_eligible = TRUE
),
mejai_events AS (
    SELECT e.match_id, e.participant_id, e.timestamp,
        CASE
            WHEN e.event_type = 'ITEM_PURCHASED' AND e.item_id = 3041 THEN 'PURCHASE'
            WHEN e.event_type = 'ITEM_SOLD' AND e.item_id = 3041 THEN 'SALE'
            WHEN e.event_type = 'ITEM_UNDO' AND e.before_item_id = 3041 THEN 'UNDO_PURCHASE'
            WHEN e.event_type = 'ITEM_UNDO' AND e.after_item_id = 3041 THEN 'UNDO_SALE'
        END AS event_category
    FROM events e
    JOIN eligible m USING (match_id)
    WHERE (e.event_type IN ('ITEM_PURCHASED', 'ITEM_SOLD') AND e.item_id = 3041)
       OR (e.event_type = 'ITEM_UNDO' AND (e.before_item_id = 3041 OR e.after_item_id = 3041))
)
SELECT event_category, COUNT(*) AS event_count,
       COUNT(DISTINCT match_id) AS affected_matches
FROM mejai_events
GROUP BY event_category
ORDER BY event_count DESC;