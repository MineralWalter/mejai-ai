BEGIN;

-- Insert a test player
INSERT INTO players (puuid, platform_id, routing_region)
VALUES ('schema_test_puuid', 'KR', 'asia');

-- Insert a test match
INSERT INTO matches (match_id, routing_region)
VALUES ('KR_SCHEMA_TEST_001', 'asia');

-- Create its processing record
INSERT INTO match_processing (match_id)
VALUES ('KR_SCHEMA_TEST_001');


-- Check the inserted records
SELECT
    p.puuid,
    p.crawl_status,
    m.match_id,
    m.expansion_status,
    mp.match_data_status,
    mp.timeline_status
FROM players p
CROSS JOIN matches m
JOIN match_processing mp USING (match_id)
WHERE p.puuid = 'schema_test_puuid'
    AND m.match_id = 'KR_SCHEMA_TEST_001';


-- Remove all test records
ROLLBACK;