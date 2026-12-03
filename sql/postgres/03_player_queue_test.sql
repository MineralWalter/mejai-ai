BEGIN;

INSERT INTO players (puuid, platform_id, routing_region)
VALUES ('schema_test_puuid', 'KR', 'asia')
ON CONFLICT (puuid) DO NOTHING;

DO $$
DECLARE
    claimed_puuid TEXT;
    claimed_token UUID;
    updated_rows INTEGER;
BEGIN
    WITH candidate AS (
        SELECT puuid
        FROM players
        WHERE puuid = 'schema_test_puuid'
          AND crawl_status = 'pending'
          AND next_attempt_at <= CURRENT_TIMESTAMP
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    )
    UPDATE players AS p
    SET
        crawl_status = 'in_progress',
        attempt_count = p.attempt_count + 1,
        last_attempt_at = CURRENT_TIMESTAMP,
        lease_token = gen_random_uuid(),
        lease_expires_at = CURRENT_TIMESTAMP + INTERVAL '5 minutes',
        last_error = NULL
    FROM candidate c
    WHERE p.puuid = c.puuid
    RETURNING p.puuid, p.lease_token
    INTO claimed_puuid, claimed_token;

    IF claimed_puuid IS NULL THEN
        RAISE EXCEPTION 'Could not claim test player';
    END IF;

    RAISE NOTICE 'Player claimed: %', claimed_puuid;


    -- Simulate an outdated worker using the wrong token.
    UPDATE players
    SET crawl_status = 'completed'
    WHERE puuid = claimed_puuid
      AND lease_token = '00000000-0000-0000-0000-000000000000';

    GET DIAGNOSTICS updated_rows = ROW_COUNT;

    IF updated_rows <> 0 THEN
        RAISE EXCEPTION 'Stale worker was incorrectly allowed to update';
    END IF;

    RAISE NOTICE 'Stale worker correctly rejected';


    -- Complete the player using the correct token.
    UPDATE players
    SET
        crawl_status = 'completed',
        completed_at = CURRENT_TIMESTAMP,
        lease_token = NULL,
        lease_expires_at = NULL,
        last_error = NULL
    WHERE puuid = claimed_puuid
      AND crawl_status = 'in_progress'
      AND lease_token = claimed_token;

    GET DIAGNOSTICS updated_rows = ROW_COUNT;

    IF updated_rows <> 1 THEN
        RAISE EXCEPTION 'Could not complete player with valid token';
    END IF;

    RAISE NOTICE 'Player successfully completed';
END $$;


-- Inspect the final state.
SELECT puuid, crawl_status, attempt_count,
       lease_token, lease_expires_at, completed_at
FROM players
WHERE puuid = 'schema_test_puuid';

ROLLBACK;