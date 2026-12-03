WITH checkpoint AS (
    SELECT
        puuid,
        LOWER(TRIM(platform)) AS checkpoint_platform,
        LOWER(TRIM(match_routing)) AS checkpoint_routing
    FROM read_csv_auto(
        'checkpoints/players_checkpoint.csv',
        header = true,
        all_varchar = true
    )
),

checkpoint_by_player AS (
    SELECT
        puuid,
        COUNT(*) AS checkpoint_rows,
        LIST_SORT(LIST_DISTINCT(LIST(checkpoint_platform))) AS checkpoint_platforms,
        LIST_SORT(LIST_DISTINCT(LIST(checkpoint_routing))) AS checkpoint_routings
    FROM checkpoint
    GROUP BY puuid
),

observed_by_player AS (
    SELECT
        p.puuid,
        COUNT(DISTINCT LOWER(m.platform_id)) AS observed_platform_count,

        LIST_SORT(
            LIST_DISTINCT(LIST(LOWER(m.platform_id)))
        ) AS observed_platforms,

        LIST_SORT(
            LIST_DISTINCT(
                LIST(
                    CASE
                        WHEN LOWER(m.platform_id) IN
                            ('vn2', 'sg2', 'tw2', 'oc1', 'ph2', 'th2')
                            THEN 'sea'
                        WHEN LOWER(m.platform_id) IN ('kr', 'jp1')
                            THEN 'asia'
                        WHEN LOWER(m.platform_id) IN
                            ('euw1', 'eun1', 'tr1', 'ru')
                            THEN 'europe'
                        WHEN LOWER(m.platform_id) IN
                            ('na1', 'br1', 'la1', 'la2')
                            THEN 'americas'
                        ELSE 'unknown'
                    END
                )
            )
        ) AS observed_routings

    FROM participants p
    JOIN matches m ON p.match_id = m.match_id
    WHERE p.puuid IS NOT NULL
      AND m.platform_id IS NOT NULL
    GROUP BY p.puuid
),

combined AS (
    SELECT
        c.*,
        o.observed_platform_count,
        o.observed_platforms,
        o.observed_routings
    FROM checkpoint_by_player c
    LEFT JOIN observed_by_player o USING (puuid)
)

SELECT
    COUNT(*) AS checkpoint_unique_puuids,

    SUM(checkpoint_rows) AS checkpoint_records,

    COUNT(*) FILTER (
        WHERE checkpoint_rows > 1
    ) AS duplicate_puuids,

    COUNT(*) FILTER (
        WHERE observed_platform_count IS NOT NULL
    ) AS found_in_parquet,

    COUNT(*) FILTER (
        WHERE observed_platform_count IS NULL
    ) AS not_found_in_parquet,

    COUNT(*) FILTER (
        WHERE observed_platform_count > 1
    ) AS observed_on_multiple_platforms,

    COUNT(*) FILTER (
        WHERE observed_platform_count IS NOT NULL
          AND EXISTS (
              SELECT 1
              FROM UNNEST(checkpoint_platforms) AS cp(platform)
              WHERE NOT LIST_CONTAINS(observed_platforms, cp.platform)
          )
    ) AS puuids_with_unmatched_platform_assignments,

    COUNT(*) FILTER (
        WHERE observed_platform_count IS NOT NULL
          AND NOT EXISTS (
              SELECT 1
              FROM UNNEST(checkpoint_platforms) AS cp(platform)
              WHERE LIST_CONTAINS(observed_platforms, cp.platform)
          )
    ) AS puuids_with_no_matching_platform_at_all,

    COUNT(*) FILTER (
        WHERE observed_platform_count IS NOT NULL
          AND EXISTS (
              SELECT 1
              FROM UNNEST(checkpoint_routings) AS cr(routing)
              WHERE NOT LIST_CONTAINS(observed_routings, cr.routing)
          )
    ) AS puuids_with_unmatched_routing_assignments

FROM combined;