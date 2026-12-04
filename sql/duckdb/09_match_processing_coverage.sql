
WITH checkpoint_matches AS (
    SELECT DISTINCT
        TRIM(match_id) AS match_id
    FROM read_csv_auto(
        'checkpoints/matches_checkpoint.csv',
        header = true,
        all_varchar = true
    )
    WHERE match_id IS NOT NULL
      AND TRIM(match_id) <> ''
),

match_output AS (
    SELECT
        TRIM(CAST(match_id AS VARCHAR)) AS match_id,
        COUNT(*) AS match_row_count
    FROM matches
    GROUP BY 1
),

participant_output AS (
    SELECT
        TRIM(CAST(match_id AS VARCHAR)) AS match_id,
        COUNT(*) AS participant_row_count
    FROM participants
    GROUP BY 1
),

snapshot_output AS (
    SELECT
        TRIM(CAST(match_id AS VARCHAR)) AS match_id,
        COUNT(*) AS snapshot_row_count
    FROM snapshots
    GROUP BY 1
),

event_output AS (
    SELECT
        TRIM(CAST(match_id AS VARCHAR)) AS match_id,
        COUNT(*) AS event_row_count
    FROM events
    GROUP BY 1
),

coverage AS (
    SELECT
        c.match_id,
        COALESCE(m.match_row_count, 0) AS match_row_count,
        COALESCE(p.participant_row_count, 0) AS participant_row_count,
        COALESCE(s.snapshot_row_count, 0) AS snapshot_row_count,
        COALESCE(e.event_row_count, 0) AS event_row_count

    FROM checkpoint_matches c

    LEFT JOIN match_output m USING (match_id)
    LEFT JOIN participant_output p USING (match_id)
    LEFT JOIN snapshot_output s USING (match_id)
    LEFT JOIN event_output e USING (match_id)
)

SELECT
    COUNT(*) AS checkpoint_matches,

    COUNT(*) FILTER (
        WHERE match_row_count > 0
    ) AS matches_with_match_output,

    COUNT(*) FILTER (
        WHERE match_row_count = 0
    ) AS matches_without_match_output,

    COUNT(*) FILTER (
        WHERE participant_row_count > 0
    ) AS matches_with_participant_output,

    COUNT(*) FILTER (
        WHERE participant_row_count = 0
    ) AS matches_without_participant_output,

    COUNT(*) FILTER (
        WHERE snapshot_row_count > 0
    ) AS matches_with_snapshot_output,

    COUNT(*) FILTER (
        WHERE snapshot_row_count = 0
    ) AS matches_without_snapshot_output,

    COUNT(*) FILTER (
        WHERE event_row_count > 0
    ) AS matches_with_event_output,

    COUNT(*) FILTER (
        WHERE event_row_count = 0
    ) AS matches_without_event_output,

    COUNT(*) FILTER (
        WHERE snapshot_row_count > 0
          AND event_row_count > 0
    ) AS matches_with_both_timeline_outputs,

    COUNT(*) FILTER (
        WHERE snapshot_row_count = 0
           OR event_row_count = 0
    ) AS matches_missing_timeline_output,

    SUBSTRING(
        STRING_AGG(match_id, ', ' ORDER BY match_id)
            FILTER (WHERE participant_row_count = 0),
        1, 500
    ) AS missing_participant_match_ids,

    SUBSTRING(
        STRING_AGG(match_id, ', ' ORDER BY match_id)
            FILTER (
                WHERE snapshot_row_count = 0
                   OR event_row_count = 0
            ),
        1, 500
    ) AS missing_timeline_match_ids

FROM coverage;