BEGIN;

ALTER TABLE players
    ADD COLUMN IF NOT EXISTS lease_token UUID;

ALTER TABLE matches
    ADD COLUMN IF NOT EXISTS expansion_lease_token UUID;

ALTER TABLE match_processing
    ADD COLUMN IF NOT EXISTS match_data_lease_token UUID,
    ADD COLUMN IF NOT EXISTS timeline_lease_token UUID;

COMMIT;