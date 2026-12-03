BEGIN;

DO $$
DECLARE
    test_puuid TEXT := 'PLAYER_REGION_SCHEMA_TEST_001';
    test_token UUID;
    affected_rows INTEGER;
    europe_status TEXT;
    americas_status TEXT;
BEGIN
    -- Create one global player identity.
    INSERT INTO players (puuid)
    VALUES (test_puuid);

    -- Associate the same player with two regions.
    INSERT INTO player_regions (puuid, routing_region)
    VALUES
        (test_puuid, 'europe'),
        (test_puuid, 'americas');

    -- Claim the Europe queue record.
    UPDATE player_regions
    SET
        crawl_status = 'in_progress',
        attempt_count = attempt_count + 1,
        last_attempt_at = CURRENT_TIMESTAMP,
        lease_expires_at = CURRENT_TIMESTAMP + INTERVAL '5 minutes',
        lease_token = gen_random_uuid()
    WHERE puuid = test_puuid
      AND routing_region = 'europe'
      AND crawl_status = 'pending'
    RETURNING lease_token INTO test_token;

    IF test_token IS NULL THEN
        RAISE EXCEPTION 'Failed to claim Europe queue record';
    END IF;

    -- Simulate a stale worker with the wrong lease token.
    UPDATE player_regions
    SET crawl_status = 'completed'
    WHERE puuid = test_puuid
      AND routing_region = 'europe'
      AND lease_token IS DISTINCT FROM test_token;

    GET DIAGNOSTICS affected_rows = ROW_COUNT;

    IF affected_rows <> 0 THEN
        RAISE EXCEPTION 'Stale worker incorrectly updated the record';
    END IF;

    -- Complete using the correct lease token.
    UPDATE player_regions
    SET
        crawl_status = 'completed',
        completed_at = CURRENT_TIMESTAMP,
        lease_expires_at = NULL,
        lease_token = NULL
    WHERE puuid = test_puuid
      AND routing_region = 'europe'
      AND lease_token = test_token;

    GET DIAGNOSTICS affected_rows = ROW_COUNT;

    IF affected_rows <> 1 THEN
        RAISE EXCEPTION 'Valid worker failed to complete the record';
    END IF;

    -- Verify that the two regions have independent states.
    SELECT crawl_status INTO europe_status
    FROM player_regions
    WHERE puuid = test_puuid AND routing_region = 'europe';

    SELECT crawl_status INTO americas_status
    FROM player_regions
    WHERE puuid = test_puuid AND routing_region = 'americas';

    IF europe_status <> 'completed'
       OR americas_status <> 'pending' THEN
        RAISE EXCEPTION 'Regional crawl states are incorrect';
    END IF;

    RAISE NOTICE 'Regional player queue test passed successfully';
END $$;

SELECT puuid, routing_region, crawl_status, attempt_count
FROM player_regions
WHERE puuid = 'PLAYER_REGION_SCHEMA_TEST_001'
ORDER BY routing_region;

ROLLBACK;