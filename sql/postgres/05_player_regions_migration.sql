BEGIN;

-- Safety check: never drop an existing player record.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM players LIMIT 1) THEN
        RAISE EXCEPTION
            'Players table is not empty. Migration cancelled.';
    END IF;
END $$;

-- Replace the old player model.
DROP TABLE players;

-- One record per globally unique Riot PUUID.
CREATE TABLE players (
    puuid TEXT PRIMARY KEY,
    discovered_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Independent crawl state for each PUUID and routing region.
CREATE TABLE player_regions (
    puuid TEXT NOT NULL
        REFERENCES players(puuid) ON DELETE CASCADE,

    routing_region TEXT NOT NULL
        CHECK (routing_region IN ('sea', 'asia', 'europe', 'americas')),

    crawl_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (crawl_status IN ('pending', 'in_progress', 'completed', 'failed')),

    attempt_count INTEGER NOT NULL DEFAULT 0
        CHECK (attempt_count >= 0),

    next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_attempt_at TIMESTAMPTZ,
    lease_expires_at TIMESTAMPTZ,
    lease_token UUID,
    completed_at TIMESTAMPTZ,
    last_error TEXT,

    discovered_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (puuid, routing_region)
);

CREATE INDEX idx_player_regions_pending
    ON player_regions (routing_region, next_attempt_at)
    WHERE crawl_status = 'pending';

CREATE INDEX idx_player_regions_expired_leases
    ON player_regions (lease_expires_at)
    WHERE crawl_status = 'in_progress';

-- Restore application permissions on the replacement tables.
GRANT SELECT, INSERT, UPDATE
    ON players, player_regions TO mejai_app;

COMMIT;