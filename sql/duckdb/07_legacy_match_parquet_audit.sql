WITH checkpoint_regions AS (
    SELECT DISTINCT
        TRIM(puuid) AS puuid,
        LOWER(TRIM(match_routing)) AS routing_region
    FROM read_csv_auto(
        'checkpoints/players_checkpoint.csv',
        header = true,
        all_varchar = true
    )
    WHERE puuid IS NOT NULL
),

observed_regions AS (
    SELECT DISTINCT
        p.puuid,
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
        END AS routing_region
    FROM participants p
    JOIN matches m USING (match_id)
    WHERE p.puuid IS NOT NULL
      AND m.platform_id IS NOT NULL
)

SELECT
    (SELECT COUNT(*) FROM checkpoint_regions)
        AS checkpoint_region_pairs,

    (SELECT COUNT(*) FROM observed_regions)
        AS observed_region_pairs,

    (
        SELECT COUNT(*)
        FROM observed_regions o
        JOIN checkpoint_regions c
          USING (puuid, routing_region)
    ) AS observed_pairs_in_checkpoint,

    (
        SELECT COUNT(*)
        FROM observed_regions o
        LEFT JOIN checkpoint_regions c
          USING (puuid, routing_region)
        WHERE c.puuid IS NULL
    ) AS observed_pairs_missing_from_checkpoint,

    (
        SELECT COUNT(*)
        FROM checkpoint_regions c
        LEFT JOIN observed_regions o
          USING (puuid, routing_region)
        WHERE o.puuid IS NULL
    ) AS checkpoint_pairs_not_observed;