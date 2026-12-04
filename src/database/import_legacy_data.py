
import csv
from pathlib import Path

from src.analysis.duckdb_client import (
    get_connection as get_duckdb_connection,
    create_parquet_views,
)
from src.database.postgres_client import get_connection as get_postgres_connection


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PLAYERS_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "players_checkpoint.csv"
MATCHES_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "matches_checkpoint.csv"

VALID_REGIONS = {"sea", "asia", "europe", "americas"}

PLATFORM_TO_REGION = {
    "vn2": "sea",
    "sg2": "sea",
    "tw2": "sea",
    "oc1": "sea",
    "ph2": "sea",
    "th2": "sea",
    "kr": "asia",
    "jp1": "asia",
    "euw1": "europe",
    "eun1": "europe",
    "tr1": "europe",
    "ru": "europe",
    "na1": "americas",
    "br1": "americas",
    "la1": "americas",
    "la2": "americas",
}

PREFIX_TO_REGION = {
    "VN2_": "sea",
    "SG2_": "sea",
    "TW2_": "sea",
    "OC1_": "sea",
    "PH2_": "sea",
    "TH2_": "sea",
    "KR_": "asia",
    "JP1_": "asia",
    "EUW1_": "europe",
    "EUN1_": "europe",
    "TR1_": "europe",
    "RU_": "europe",
    "NA1_": "americas",
    "BR1_": "americas",
    "LA1_": "americas",
    "LA2_": "americas",
}

EXPECTED_MISSING_PARTICIPANTS = {
    "KR_8109292182",
}

EXPECTED_MISSING_TIMELINES = {
    "EUW1_7929504202",
    "KR_8109292182",
}


def read_player_checkpoint():
    pairs = set()

    with PLAYERS_CHECKPOINT.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        required = {"puuid", "platform", "match_routing"}

        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"Unexpected player checkpoint columns: {reader.fieldnames}"
            )

        for line_number, row in enumerate(reader, start=2):
            puuid = (row.get("puuid") or "").strip()
            region = (row.get("match_routing") or "").strip().lower()

            if not puuid:
                continue

            if region not in VALID_REGIONS:
                raise ValueError(
                    f"Invalid routing region on player CSV line {line_number}: "
                    f"{region!r}"
                )

            # platform is intentionally not imported as a canonical
            # player attribute. Its historical values are inconsistent.
            pairs.add((puuid, region))

    return pairs


def read_match_checkpoint():
    match_ids = set()

    with MATCHES_CHECKPOINT.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames or "match_id" not in reader.fieldnames:
            raise ValueError(
                f"Unexpected match checkpoint columns: {reader.fieldnames}"
            )

        for row in reader:
            match_id = (row.get("match_id") or "").strip()

            if match_id:
                match_ids.add(match_id)

    return match_ids


def region_from_match_id(match_id):
    match_id = str(match_id).upper()

    for prefix, region in PREFIX_TO_REGION.items():
        if match_id.startswith(prefix):
            return region

    return None


def region_from_platform(platform_id):
    platform_id = str(platform_id).strip().lower()
    return PLATFORM_TO_REGION.get(platform_id)


def get_parquet_ids(connection, table):
    query = f"""
        SELECT DISTINCT TRIM(CAST(match_id AS VARCHAR))
        FROM {table}
        WHERE match_id IS NOT NULL
    """

    return {
        row[0]
        for row in connection.execute(query).fetchall()
        if row[0]
    }


def collect_parquet_data(connection):
    # Match ID is the primary source for routing.
    # Platform ID is used as a cross-check when available.
    match_rows = connection.execute("""
        SELECT
            TRIM(CAST(match_id AS VARCHAR)) AS match_id,
            NULLIF(
                LOWER(TRIM(CAST(platform_id AS VARCHAR))),
                ''
            ) AS platform_id,
            COUNT(*) AS row_count
        FROM matches
        GROUP BY 1, 2
    """).fetchall()

    match_regions = {}

    for match_id, platform_id, row_count in match_rows:
        if not match_id:
            raise ValueError("Found a match row with a missing match ID")

        if row_count != 1:
            raise ValueError(
                f"Match {match_id} has {row_count} metadata rows"
            )

        if match_id in match_regions:
            raise ValueError(
                f"Match {match_id} appears under multiple platform IDs"
            )

        # Match ID prefix determines the expected routing region.
        prefix_region = region_from_match_id(match_id)

        if prefix_region is None:
            raise ValueError(
                f"Unknown match ID routing prefix: {match_id}"
            )

        # Platform ID is optional, but must agree when present.
        if platform_id is not None:
            platform_region = region_from_platform(platform_id)

            if platform_region is None:
                raise ValueError(
                    f"Unknown platform ID for {match_id}: {platform_id}"
                )

            if prefix_region != platform_region:
                raise ValueError(
                    f"Routing mismatch for {match_id}: "
                    f"prefix={prefix_region}, platform={platform_region}"
                )

        match_regions[match_id] = prefix_region

    parquet_match_ids = set(match_regions)

    # Build observed PUUID / regional associations from participants.
    observed_rows = connection.execute("""
        SELECT DISTINCT
            TRIM(CAST(p.puuid AS VARCHAR)) AS puuid,
            LOWER(TRIM(CAST(m.platform_id AS VARCHAR))) AS platform_id
        FROM participants p
        JOIN matches m USING (match_id)
        WHERE p.puuid IS NOT NULL
          AND TRIM(CAST(p.puuid AS VARCHAR)) <> ''
          AND m.platform_id IS NOT NULL
    """).fetchall()

    observed_pairs = set()

    for puuid, platform_id in observed_rows:
        region = region_from_platform(platform_id)

        if region is None:
            raise ValueError(
                f"Unknown platform for participant {puuid}: {platform_id}"
            )

        observed_pairs.add((puuid, region))

    snapshot_ids = get_parquet_ids(connection, "snapshots")
    event_ids = get_parquet_ids(connection, "events")
    participant_match_ids = get_parquet_ids(connection, "participants")

    # All output match IDs must belong to the checkpoint match set.
    for table_name, ids in (
        ("participants", participant_match_ids),
        ("snapshots", snapshot_ids),
        ("events", event_ids),
    ):
        unexpected = ids - parquet_match_ids

        if unexpected:
            raise ValueError(
                f"{table_name} contains match IDs without match metadata: "
                f"{sorted(unexpected)[:10]}"
            )

    return (
        match_regions,
        observed_pairs,
        participant_match_ids,
        snapshot_ids,
        event_ids,
    )


def validate_audit(
    checkpoint_pairs,
    checkpoint_match_ids,
    match_regions,
    observed_pairs,
    participant_match_ids,
    snapshot_ids,
    event_ids,
):
    checkpoint_players = {puuid for puuid, _ in checkpoint_pairs}
    observed_players = {puuid for puuid, _ in observed_pairs}

    all_players = checkpoint_players | observed_players
    all_pairs = checkpoint_pairs | observed_pairs

    parquet_match_ids = set(match_regions)

    missing_participants = parquet_match_ids - participant_match_ids
    missing_timelines = parquet_match_ids - (snapshot_ids & event_ids)

    checks = {
        "checkpoint PUUIDs": len(checkpoint_players),
        "observed PUUIDs": len(observed_players),
        "combined PUUIDs": len(all_players),
        "checkpoint regional pairs": len(checkpoint_pairs),
        "observed regional pairs": len(observed_pairs),
        "combined regional pairs": len(all_pairs),
        "checkpoint matches": len(checkpoint_match_ids),
        "Parquet matches": len(parquet_match_ids),
        "matches with both timeline outputs": len(snapshot_ids & event_ids),
    }

    expected = {
        "checkpoint PUUIDs": 147808,
        "observed PUUIDs": 147807,
        "combined PUUIDs": 147811,
        "checkpoint regional pairs": 147816,
        "observed regional pairs": 147815,
        "combined regional pairs": 147819,
        "checkpoint matches": 80824,
        "Parquet matches": 80824,
        "matches with both timeline outputs": 80822,
    }

    print("\nSource audit:")
    for label, actual in checks.items():
        print(f"{label}: {actual:,}")

    if checks != expected:
        raise RuntimeError(
            "Source counts differ from the completed audit. "
            "No PostgreSQL records have been imported."
        )

    if checkpoint_match_ids != parquet_match_ids:
        raise RuntimeError(
            "Checkpoint and Parquet match IDs do not match."
        )

    if missing_participants != EXPECTED_MISSING_PARTICIPANTS:
        raise RuntimeError(
            f"Unexpected missing participant matches: {missing_participants}"
        )

    if missing_timelines != EXPECTED_MISSING_TIMELINES:
        raise RuntimeError(
            f"Unexpected missing timeline matches: {missing_timelines}"
        )

    if snapshot_ids != event_ids:
        raise RuntimeError(
            "Snapshot and event coverage differs. Review before importing."
        )

    print("\nSource audit passed.")
    print(f"Missing participant output: {sorted(missing_participants)}")
    print(f"Missing timeline output: {sorted(missing_timelines)}")

    return all_players, all_pairs, parquet_match_ids


def execute_many_in_chunks(cursor, sql, rows, batch_size=2000):
    for start in range(0, len(rows), batch_size):
        cursor.executemany(
            sql,
            rows[start:start + batch_size],
        )


def import_into_postgres(players, player_regions, match_regions,
                         snapshot_ids, event_ids):

    player_rows = [(puuid,) for puuid in sorted(players)]

    region_rows = [
        (puuid, region, "legacy_unknown")
        for puuid, region in sorted(player_regions)
    ]

    match_rows = [
        (match_id, region, "legacy_unknown")
        for match_id, region in sorted(match_regions.items())
    ]

    processing_rows = []

    for match_id in sorted(match_regions):
        # A match metadata row proves that the match extraction stage
        # produced an output. It does not imply research-data validity.
        match_data_status = "completed"

        # Timeline completion requires both snapshots and events.
        # Missing historical output is not enough evidence to call
        # the original attempt a failure.
        if match_id in snapshot_ids and match_id in event_ids:
            timeline_status = "completed"
        else:
            timeline_status = "legacy_unknown"

        processing_rows.append(
            (match_id, match_data_status, timeline_status)
        )

    with get_postgres_connection() as connection:
        with connection.cursor() as cursor:

            print("\nImporting players...")
            execute_many_in_chunks(
                cursor,
                """
                INSERT INTO players (puuid)
                VALUES (%s)
                ON CONFLICT (puuid) DO NOTHING
                """,
                player_rows,
            )

            print("Importing player-region associations...")
            execute_many_in_chunks(
                cursor,
                """
                INSERT INTO player_regions (
                    puuid,
                    routing_region,
                    crawl_status
                )
                VALUES (%s, %s, %s)
                ON CONFLICT (puuid, routing_region) DO NOTHING
                """,
                region_rows,
            )

            print("Importing matches...")
            execute_many_in_chunks(
                cursor,
                """
                INSERT INTO matches (
                    match_id,
                    routing_region,
                    expansion_status
                )
                VALUES (%s, %s, %s)
                ON CONFLICT (match_id) DO NOTHING
                """,
                match_rows,
            )

            print("Importing match-processing records...")
            execute_many_in_chunks(
                cursor,
                """
                INSERT INTO match_processing (
                    match_id,
                    match_data_status,
                    timeline_status
                )
                VALUES (%s, %s, %s)
                ON CONFLICT (match_id) DO NOTHING
                """,
                processing_rows,
            )

            # Verify that all expected identities and associations exist.
            cursor.execute(
                "SELECT puuid FROM players WHERE puuid = ANY(%s)",
                (sorted(players),),
            )
            actual_players = {row[0] for row in cursor.fetchall()}

            if actual_players != players:
                raise RuntimeError("Player identity verification failed")

            cursor.execute(
                """
                SELECT puuid, routing_region
                FROM player_regions
                WHERE puuid = ANY(%s)
                """,
                (sorted(players),),
            )
            actual_regions = set(cursor.fetchall())

            if not player_regions.issubset(actual_regions):
                raise RuntimeError(
                    "Player-region association verification failed"
                )

            # Verify match routing without overwriting pre-existing values.
            cursor.execute(
                """
                SELECT match_id, routing_region
                FROM matches
                WHERE match_id = ANY(%s)
                """,
                (sorted(match_regions),),
            )
            actual_match_regions = dict(cursor.fetchall())

            for match_id, expected_region in match_regions.items():
                if actual_match_regions.get(match_id) != expected_region:
                    raise RuntimeError(
                        f"Match routing verification failed for {match_id}"
                    )

            cursor.execute(
                """
                SELECT match_id
                FROM match_processing
                WHERE match_id = ANY(%s)
                """,
                (sorted(match_regions),),
            )
            actual_processing = {row[0] for row in cursor.fetchall()}

            if actual_processing != set(match_regions):
                raise RuntimeError(
                    "Match-processing record verification failed"
                )

            cursor.execute("""
                SELECT 'players', COUNT(*) FROM players
                UNION ALL
                SELECT 'player_regions', COUNT(*) FROM player_regions
                UNION ALL
                SELECT 'matches', COUNT(*) FROM matches
                UNION ALL
                SELECT 'match_processing', COUNT(*) FROM match_processing
            """)

            final_counts = cursor.fetchall()

    # The connection context commits only if all operations and
    # verification queries succeed. Otherwise, it rolls back.
    print("\nPostgreSQL import committed successfully.")

    for table_name, count in final_counts:
        print(f"{table_name}: {count:,}")


def main():
    if not PLAYERS_CHECKPOINT.is_file():
        raise FileNotFoundError(PLAYERS_CHECKPOINT)

    if not MATCHES_CHECKPOINT.is_file():
        raise FileNotFoundError(MATCHES_CHECKPOINT)

    print("Reading checkpoint files...")

    checkpoint_pairs = read_player_checkpoint()
    checkpoint_match_ids = read_match_checkpoint()

    print("Reading existing Parquet datasets...")

    duckdb_connection = get_duckdb_connection()

    try:
        create_parquet_views(duckdb_connection)

        (
            match_regions,
            observed_pairs,
            participant_match_ids,
            snapshot_ids,
            event_ids,
        ) = collect_parquet_data(duckdb_connection)

    finally:
        duckdb_connection.close()

    all_players, all_pairs, match_ids = validate_audit(
        checkpoint_pairs,
        checkpoint_match_ids,
        match_regions,
        observed_pairs,
        participant_match_ids,
        snapshot_ids,
        event_ids,
    )

    print("\nImport plan:")
    print(f"Players: {len(all_players):,}")
    print(f"Player-region associations: {len(all_pairs):,}")
    print(f"Matches: {len(match_ids):,}")
    print(f"Match-processing records: {len(match_ids):,}")

    print("\nHistorical status policy:")
    print("Player-region crawl: legacy_unknown")
    print("Match expansion: legacy_unknown")
    print("Match metadata: completed")
    print("Timeline: completed where both outputs exist; otherwise legacy_unknown")

    import_into_postgres(
        all_players,
        all_pairs,
        match_regions,
        snapshot_ids,
        event_ids,
    )


if __name__ == "__main__":
    main()
