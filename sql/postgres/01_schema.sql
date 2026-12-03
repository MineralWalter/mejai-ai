BEGIN;

CREATE TABLE IF NOT EXISTS players (
    puuid TEXT PRIMARY KEY,
    platform_id TEXT NOT NULL,
    routing_region TEXT NOT NULL
        CHECK (routing_region IN ('sea', 'asia', 'europe', 'americas')),

    crawl_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (crawl_status IN ('pending', 'in_progress', 'completed', 'failed')),

    attempt_count INTEGER NOT NULL DEFAULT 0
        CHECK (attempt_count >= 0),

    next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_attempt_at TIMESTAMPTZ,
    lease_expires_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    last_error TEXT,

    discovered_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS matches (
    match_id TEXT PRIMARY KEY,
    routing_region TEXT NOT NULL
        CHECK (routing_region IN ('sea', 'asia', 'europe', 'americas')),

    expansion_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (expansion_status IN ('pending', 'in_progress', 'completed', 'failed')),

    expansion_attempts INTEGER NOT NULL DEFAULT 0
        CHECK (expansion_attempts >= 0),

    next_expansion_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_expansion_attempt_at TIMESTAMPTZ,
    expansion_lease_expires_at TIMESTAMPTZ,
    expansion_completed_at TIMESTAMPTZ,
    last_expansion_error TEXT,

    discovered_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


CREATE TABLE IF NOT EXISTS match_processing (
    match_id TEXT PRIMARY KEY
        REFERENCES matches(match_id) ON DELETE CASCADE,

    -- Match metadata and participants
    match_data_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (match_data_status IN ('pending', 'in_progress', 'completed', 'failed')),

    match_data_attempts INTEGER NOT NULL DEFAULT 0
        CHECK (match_data_attempts >= 0),

    next_match_data_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    match_data_last_attempt_at TIMESTAMPTZ,
    match_data_lease_expires_at TIMESTAMPTZ,
    match_data_completed_at TIMESTAMPTZ,
    match_data_last_error TEXT,

    -- Timeline, snapshots and events
    timeline_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (timeline_status IN ('pending', 'in_progress', 'completed', 'failed')),

    timeline_attempts INTEGER NOT NULL DEFAULT 0
        CHECK (timeline_attempts >= 0),

    next_timeline_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    timeline_last_attempt_at TIMESTAMPTZ,
    timeline_lease_expires_at TIMESTAMPTZ,
    timeline_completed_at TIMESTAMPTZ,
    timeline_last_error TEXT
);

CREATE INDEX IF NOT EXISTS idx_players_pending
    ON players (routing_region, next_attempt_at)
    WHERE crawl_status = 'pending';

CREATE INDEX IF NOT EXISTS idx_players_expired_leases
    ON players (lease_expires_at)
    WHERE crawl_status = 'in_progress';


CREATE INDEX IF NOT EXISTS idx_matches_pending_expansion
    ON matches (routing_region, next_expansion_at)
    WHERE expansion_status = 'pending';

CREATE INDEX IF NOT EXISTS idx_matches_expired_expansion
    ON matches (expansion_lease_expires_at)
    WHERE expansion_status = 'in_progress';


CREATE INDEX IF NOT EXISTS idx_match_data_pending
    ON match_processing (next_match_data_at)
    WHERE match_data_status = 'pending';

CREATE INDEX IF NOT EXISTS idx_match_data_expired
    ON match_processing (match_data_lease_expires_at)
    WHERE match_data_status = 'in_progress';


CREATE INDEX IF NOT EXISTS idx_timeline_pending
    ON match_processing (next_timeline_at)
    WHERE timeline_status = 'pending';

CREATE INDEX IF NOT EXISTS idx_timeline_expired
    ON match_processing (timeline_lease_expires_at)
    WHERE timeline_status = 'in_progress';


COMMIT;
