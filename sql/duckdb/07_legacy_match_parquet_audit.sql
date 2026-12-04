
WITH normalized AS (
    SELECT
        NULLIF(TRIM(CAST(match_id AS VARCHAR)), '') AS match_id,
        NULLIF(LOWER(TRIM(CAST(platform_id AS VARCHAR))), '') AS platform_id,
        game_id,
        game_version,
        queue_id,
        game_mode,
        end_of_game_result
    FROM matches
),

audit AS (
    SELECT
        COUNT(*) AS total_rows,

        COUNT(*) FILTER (
            WHERE match_id IS NULL
        ) AS missing_match_ids,

        COUNT(DISTINCT match_id) AS distinct_match_ids,

        COUNT(*) FILTER (
            WHERE platform_id IS NULL
        ) AS missing_platform_ids

    FROM normalized
),

details AS (
    SELECT
        *,
        COUNT(*) OVER (
            PARTITION BY match_id
        ) AS match_id_row_count
    FROM normalized
)

SELECT
    d.match_id,
    d.platform_id,
    d.game_id,
    d.game_version,
    d.queue_id,
    d.game_mode,
    d.end_of_game_result,
    d.match_id_row_count,

    a.total_rows,
    a.missing_match_ids,
    a.distinct_match_ids,
    a.missing_platform_ids

FROM details d
CROSS JOIN audit a

WHERE d.match_id IS NULL
   OR d.platform_id IS NULL
   OR d.match_id_row_count > 1

ORDER BY d.match_id;
