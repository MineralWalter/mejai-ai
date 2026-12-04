
from src.database.postgres_client import get_connection
from src.api.match_data_worker import register_discovered_players


TEST_IDS = {
    "new": "POSTGRES_WORKER_TEST_NEW",
    "legacy": "POSTGRES_WORKER_TEST_LEGACY",
    "completed": "POSTGRES_WORKER_TEST_COMPLETED",
    "cross_region": "POSTGRES_WORKER_TEST_CROSS_REGION",
}

TEST_PUUIDS = list(TEST_IDS.values())


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def prepare_test_records():
    """Create the existing players and regional associations for the test."""

    with get_connection() as connection:
        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT COUNT(*)
                FROM players
                WHERE puuid = ANY(%s)
                """,
                (TEST_PUUIDS,),
            )

            if cursor.fetchone()[0]:
                raise RuntimeError(
                    "Synthetic player records already exist. "
                    "Clean them up before running the test."
                )

            # These three players already exist.
            cursor.executemany(
                """
                INSERT INTO players (puuid)
                VALUES (%s)
                """,
                [
                    (TEST_IDS["legacy"],),
                    (TEST_IDS["completed"],),
                    (TEST_IDS["cross_region"],),
                ],
            )

            # Existing regional associations have different states.
            cursor.execute(
                """
                INSERT INTO player_regions (
                    puuid,
                    routing_region,
                    crawl_status,
                    attempt_count,
                    completed_at
                )
                VALUES
                    (%s, 'sea', 'legacy_unknown', 0, NULL),
                    (%s, 'sea', 'completed', 2, CURRENT_TIMESTAMP),
                    (%s, 'asia', 'legacy_unknown', 0, NULL)
                """,
                (
                    TEST_IDS["legacy"],
                    TEST_IDS["completed"],
                    TEST_IDS["cross_region"],
                ),
            )


def get_states():
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    puuid,
                    routing_region,
                    crawl_status,
                    attempt_count,
                    completed_at
                FROM player_regions
                WHERE puuid = ANY(%s)
                """,
                (TEST_PUUIDS,),
            )

            return {
                (row[0], row[1]): row[2:]
                for row in cursor.fetchall()
            }


def test_registration():
    print("\n1. Testing new player registration...")

    participants = [
        {"puuid": TEST_IDS["new"]},
        {"puuid": TEST_IDS["legacy"]},
        {"puuid": TEST_IDS["completed"]},
        {"puuid": TEST_IDS["cross_region"]},
        {"puuid": TEST_IDS["new"]},  # Duplicate on purpose
    ]

    registered = register_discovered_players(participants, "sea")

    check(registered == 4, "Unique player count incorrect")

    states = get_states()

    # New player.
    new_state = states.get((TEST_IDS["new"], "sea"))
    check(new_state is not None, "New player association missing")
    check(new_state[0] == "pending", "New player is not pending")

    print("   PASS: new player registered")


    # Legacy association.
    legacy_state = states.get((TEST_IDS["legacy"], "sea"))
    check(legacy_state is not None, "Legacy association missing")
    check(
        legacy_state[0] == "pending",
        "legacy_unknown association was not activated",
    )

    print("   PASS: legacy_unknown association activated")


    # Completed association.
    completed_state = states.get((TEST_IDS["completed"], "sea"))
    check(completed_state is not None, "Completed association missing")
    check(
        completed_state[0] == "completed",
        "Completed association was incorrectly reset",
    )
    check(
        completed_state[1] == 2,
        "Completed player's attempt count changed",
    )
    check(
        completed_state[2] is not None,
        "Completed timestamp was lost",
    )

    print("   PASS: completed association preserved")


    # Cross-region association.
    cross_sea = states.get((TEST_IDS["cross_region"], "sea"))
    cross_asia = states.get((TEST_IDS["cross_region"], "asia"))

    check(cross_sea is not None, "SEA association was not created")
    check(cross_sea[0] == "pending", "SEA association is not pending")
    check(cross_asia is not None, "Existing Asia association disappeared")
    check(
        cross_asia[0] == "legacy_unknown",
        "SEA registration incorrectly changed the Asia association",
    )

    print("   PASS: regional associations remain independent")


    # Verify duplicate execution is safe.
    second = register_discovered_players(participants, "sea")

    check(second == 4, "Second registration returned incorrect count")

    final_states = get_states()

    check(
        final_states[(TEST_IDS["completed"], "sea")][0] == "completed",
        "Repeated registration reset completed player",
    )

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM players
                WHERE puuid = ANY(%s)
                """,
                (TEST_PUUIDS,),
            )
            player_count = cursor.fetchone()[0]

    check(player_count == 4, "Duplicate player records were created")

    print("   PASS: repeated registration created no duplicates")


def neutralise_test_records():
    """Keep synthetic records out of active queues before manual cleanup."""

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE player_regions
                SET
                    crawl_status = 'legacy_unknown',
                    attempt_count = 0,
                    next_attempt_at = CURRENT_TIMESTAMP,
                    completed_at = NULL,
                    lease_token = NULL,
                    lease_expires_at = NULL,
                    last_error = NULL
                WHERE puuid = ANY(%s)
                """,
                (TEST_PUUIDS,),
            )


def main():
    print("PostgreSQL participant registration tests")

    prepared = False

    try:
        prepare_test_records()
        prepared = True

        test_registration()

        print("\nALL PARTICIPANT REGISTRATION TESTS PASSED")

    finally:
        if prepared:
            neutralise_test_records()
            print("\nSynthetic player records neutralised.")
            print("Run the cleanup command supplied separately.")


if __name__ == "__main__":
    main()
