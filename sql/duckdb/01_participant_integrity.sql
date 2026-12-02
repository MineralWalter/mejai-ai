SELECT 'snapshots' AS dataset, COUNT(*) AS rows
FROM snapshots
WHERE match_id = 'KR_8109292182'

UNION ALL

SELECT 'events', COUNT(*)
FROM events
WHERE match_id = 'KR_8109292182';