SELECT
    status,
    COUNT(*) AS purchase_episodes,
    COUNT(DISTINCT match_id) AS unique_matches,
    COUNT(DISTINCT (match_id, participant_id)) AS unique_player_matches,
    ROUND(AVG(time_held_ms) / 60000.0, 2) AS average_holding_minutes,
    ROUND(MEDIAN(time_held_ms) / 60000.0, 2) AS median_holding_minutes
FROM read_json_auto('data/analysis/mejai_purchase_lifecycles.json')
GROUP BY status
ORDER BY purchase_episodes DESC;