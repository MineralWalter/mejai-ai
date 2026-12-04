
BEGIN;

-- Insert a synthetic player.
INSERT INTO players (puuid)
VALUES ('POSTGRES_SCHEMA_SMOKE_PLAYER_001');

-- Create its regional association.
INSERT INTO player_regions (puuid, routing_region)
VALUES ('POSTGRES_SCHEMA_SMOKE_PLAYER_001', 'asia');

-- Insert a synthetic match.
INSERT INTO matches (match_id, routing_region)
VALUES ('KR_SCHEMA_SMOKE_001', 'asia');

-- Create its processing record.
INSERT INTO match_processing (match_id)
VALUES ('KR_SCHEMA_SMOKE_001');


-- Check the inserted records.
SELECT
    p.puuid,
    pr.routing_region AS player_routing_region,
    pr.crawl_status,
    m.match_id,
    m.routing_region AS match_routing_region,
    mp.match_data_status,
    mp.timeline_status
FROM players p
JOIN player_regions pr USING (puuid)
CROSS JOIN matches m
JOIN match_processing mp USING (match_id)
WHERE p.puuid = 'POSTGRES_SCHEMA_SMOKE_PLAYER_001'
  AND m.match_id = 'KR_SCHEMA_SMOKE_001';

ROLLBACK;

BEGIN;

-- Insert a synthetic player.
INSERT INTO players (puuid)
VALUES ('POSTGRES_SCHEMA_SMOKE_PLAYER_001');

-- Create its regional association.
INSERT INTO player_regions (puuid, routing_region)
VALUES ('POSTGRES_SCHEMA_SMOKE_PLAYER_001', 'asia');

-- Insert a synthetic match.
INSERT INTO matches (match_id, routing_region)
VALUES ('KR_SCHEMA_SMOKE_001', 'asia');

-- Create its processing record.
INSERT INTO match_processing (match_id)
VALUES ('KR_SCHEMA_SMOKE_001');


-- Check the inserted records.
SELECT
    p.puuid,
    pr.routing_region AS player_routing_region,
    pr.crawl_status,
    m.match_id,
    m.routing_region AS match_routing_region,
    mp.match_data_status,
    mp.timeline_status
FROM players p
JOIN player_regions pr USING (puuid)
CROSS JOIN matches m
JOIN match_processing mp USING (match_id)
WHERE p.puuid = 'POSTGRES_SCHEMA_SMOKE_PLAYER_001'
  AND m.match_id = 'KR_SCHEMA_SMOKE_001';

ROLLBACK;
