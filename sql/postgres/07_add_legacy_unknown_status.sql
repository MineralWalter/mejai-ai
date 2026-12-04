
BEGIN;

-- Player-region crawl history
ALTER TABLE player_regions
    DROP CONSTRAINT player_regions_crawl_status_check,
    ADD CONSTRAINT player_regions_crawl_status_check
        CHECK (
            crawl_status IN (
                'pending',
                'in_progress',
                'completed',
                'failed',
                'legacy_unknown'
            )
        );

-- Match expansion history
ALTER TABLE matches
    DROP CONSTRAINT matches_expansion_status_check,
    ADD CONSTRAINT matches_expansion_status_check
        CHECK (
            expansion_status IN (
                'pending',
                'in_progress',
                'completed',
                'failed',
                'legacy_unknown'
            )
        );

-- Match metadata processing history
ALTER TABLE match_processing
    DROP CONSTRAINT match_processing_match_data_status_check,
    ADD CONSTRAINT match_processing_match_data_status_check
        CHECK (
            match_data_status IN (
                'pending',
                'in_progress',
                'completed',
                'failed',
                'legacy_unknown'
            )
        );

-- Timeline processing history
ALTER TABLE match_processing
    DROP CONSTRAINT match_processing_timeline_status_check,
    ADD CONSTRAINT match_processing_timeline_status_check
        CHECK (
            timeline_status IN (
                'pending',
                'in_progress',
                'completed',
                'failed',
                'legacy_unknown'
            )
        );

COMMIT;
