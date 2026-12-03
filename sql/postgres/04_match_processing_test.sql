
BEGIN;

-- Create test match and processing record.
INSERT INTO matches (match_id, routing_region)
VALUES ('KR_SCHEMA_TEST_001', 'asia')
ON CONFLICT (match_id) DO NOTHING;

INSERT INTO match_processing (match_id)
VALUES ('KR_SCHEMA_TEST_001')
ON CONFLICT (match_id) DO NOTHING;


DO $$
DECLARE
    test_match_id TEXT := 'KR_SCHEMA_TEST_001';
    expansion_token UUID;
    match_data_token UUID;
    timeline_token UUID;
    updated_rows INTEGER;
BEGIN

    -- 1. Claim match expansion.
    WITH candidate AS (
        SELECT match_id
        FROM matches
        WHERE match_id = test_match_id
          AND expansion_status = 'pending'
          AND next_expansion_at <= CURRENT_TIMESTAMP
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    )
    UPDATE matches m
    SET expansion_status = 'in_progress',
        expansion_attempts = expansion_attempts + 1,
        last_expansion_attempt_at = CURRENT_TIMESTAMP,
        expansion_lease_token = gen_random_uuid(),
        expansion_lease_expires_at = CURRENT_TIMESTAMP + INTERVAL '5 minutes'
    FROM candidate c
    WHERE m.match_id = c.match_id
    RETURNING m.expansion_lease_token INTO expansion_token;

    IF expansion_token IS NULL THEN
        RAISE EXCEPTION 'Could not claim expansion';
    END IF;


    -- Complete expansion.
    UPDATE matches
    SET expansion_status = 'completed',
        expansion_completed_at = CURRENT_TIMESTAMP,
        expansion_lease_token = NULL,
        expansion_lease_expires_at = NULL
    WHERE match_id = test_match_id
      AND expansion_lease_token = expansion_token;

    GET DIAGNOSTICS updated_rows = ROW_COUNT;

    IF updated_rows <> 1 THEN
        RAISE EXCEPTION 'Expansion completion failed';
    END IF;


    -- 2. Claim match metadata processing.
    WITH candidate AS (
        SELECT match_id
        FROM match_processing
        WHERE match_id = test_match_id
          AND match_data_status = 'pending'
          AND next_match_data_at <= CURRENT_TIMESTAMP
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    )
    UPDATE match_processing mp
    SET match_data_status = 'in_progress',
        match_data_attempts = match_data_attempts + 1,
        match_data_last_attempt_at = CURRENT_TIMESTAMP,
        match_data_lease_token = gen_random_uuid(),
        match_data_lease_expires_at = CURRENT_TIMESTAMP + INTERVAL '5 minutes'
    FROM candidate c
    WHERE mp.match_id = c.match_id
    RETURNING mp.match_data_lease_token INTO match_data_token;

    IF match_data_token IS NULL THEN
        RAISE EXCEPTION 'Could not claim match metadata';
    END IF;


    -- 3. Claim timeline independently.
    WITH candidate AS (
        SELECT match_id
        FROM match_processing
        WHERE match_id = test_match_id
          AND timeline_status = 'pending'
          AND next_timeline_at <= CURRENT_TIMESTAMP
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    )
    UPDATE match_processing mp
    SET timeline_status = 'in_progress',
        timeline_attempts = timeline_attempts + 1,
        timeline_last_attempt_at = CURRENT_TIMESTAMP,
        timeline_lease_token = gen_random_uuid(),
        timeline_lease_expires_at = CURRENT_TIMESTAMP + INTERVAL '5 minutes'
    FROM candidate c
    WHERE mp.match_id = c.match_id
    RETURNING mp.timeline_lease_token INTO timeline_token;

    IF timeline_token IS NULL THEN
        RAISE EXCEPTION 'Could not claim timeline';
    END IF;


    -- Complete metadata processing.
    UPDATE match_processing
    SET match_data_status = 'completed',
        match_data_completed_at = CURRENT_TIMESTAMP,
        match_data_lease_token = NULL,
        match_data_lease_expires_at = NULL
    WHERE match_id = test_match_id
      AND match_data_lease_token = match_data_token;

    GET DIAGNOSTICS updated_rows = ROW_COUNT;

    IF updated_rows <> 1 THEN
        RAISE EXCEPTION 'Match metadata completion failed';
    END IF;


    -- Confirm timeline remains independently in progress.
    IF NOT EXISTS (
        SELECT 1
        FROM match_processing
        WHERE match_id = test_match_id
          AND timeline_status = 'in_progress'
          AND timeline_lease_token = timeline_token
    ) THEN
        RAISE EXCEPTION 'Timeline state changed unexpectedly';
    END IF;


    -- Complete timeline processing.
    UPDATE match_processing
    SET timeline_status = 'completed',
        timeline_completed_at = CURRENT_TIMESTAMP,
        timeline_lease_token = NULL,
        timeline_lease_expires_at = NULL
    WHERE match_id = test_match_id
      AND timeline_lease_token = timeline_token;

    GET DIAGNOSTICS updated_rows = ROW_COUNT;

    IF updated_rows <> 1 THEN
        RAISE EXCEPTION 'Timeline completion failed';
    END IF;

    RAISE NOTICE 'All match processing stages completed successfully';

END $$;


SELECT
    m.match_id,
    m.expansion_status,
    mp.match_data_status,
    mp.timeline_status,
    m.expansion_attempts,
    mp.match_data_attempts,
    mp.timeline_attempts
FROM matches m
JOIN match_processing mp USING (match_id)
WHERE m.match_id = 'KR_SCHEMA_TEST_001';

ROLLBACK;
