WITH checkpoint AS (
    SELECT DISTINCT puuid
    FROM read_csv_auto(
        'checkpoints/players_checkpoint.csv',
        header = true,
        all_varchar = true
    )
    WHERE puuid IS NOT NULL
),

parquet_players AS (
    SELECT DISTINCT puuid
    FROM participants
    WHERE puuid IS NOT NULL
)

SELECT
    (SELECT COUNT(*) FROM checkpoint)
        AS checkpoint_puuids,

    (SELECT COUNT(*) FROM parquet_players)
        AS parquet_puuids,

    (
        SELECT COUNT(*)
        FROM parquet_players p
        WHERE NOT EXISTS (
            SELECT 1 FROM checkpoint c
            WHERE c.puuid = p.puuid
        )
    ) AS parquet_players_missing_from_checkpoint,

    (
        SELECT COUNT(*)
        FROM checkpoint c
        WHERE NOT EXISTS (
            SELECT 1 FROM parquet_players p
            WHERE p.puuid = c.puuid
        )
    ) AS checkpoint_players_not_in_parquet;