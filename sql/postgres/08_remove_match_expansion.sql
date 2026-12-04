
BEGIN;

-- Safety check:
-- Only remove the old expansion queue if every historical
-- match is still marked legacy_unknown.
DO $$
DECLARE
    unexpected_count BIGINT;
BEGIN
    SELECT COUNT(*)
    INTO unexpected_count
    FROM matches
    WHERE expansion_status IS DISTINCT FROM 'legacy_unknown';

    IF unexpected_count > 0 THEN
        RAISE EXCEPTION
            'Migration cancelled: % matches have an expansion status other than legacy_unknown.',
            unexpected_count;
    END IF;
END $$;


-- Remove obsolete expansion indexes.
DROP INDEX IF EXISTS idx_matches_pending_expansion;
DROP INDEX IF EXISTS idx_matches_expired_expansion;


-- Remove the old expansion status constraint.
ALTER TABLE matches
    DROP CONSTRAINT IF EXISTS matches_expansion_status_check;


-- Remove obsolete expansion queue columns.
ALTER TABLE matches
    DROP COLUMN IF EXISTS expansion_status,
    DROP COLUMN IF EXISTS expansion_attempts,
    DROP COLUMN IF EXISTS next_expansion_at,
    DROP COLUMN IF EXISTS last_expansion_attempt_at,
    DROP COLUMN IF EXISTS expansion_lease_expires_at,
    DROP COLUMN IF EXISTS expansion_completed_at,
    DROP COLUMN IF EXISTS last_expansion_error,
    DROP COLUMN IF EXISTS expansion_lease_token;

COMMIT;
