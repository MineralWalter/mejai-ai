
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

from src.database.postgres_client import get_connection

from src.database.match_queue import (
    claim_match_expansion,
    complete_match_expansion,
    fail_match_expansion,
    renew_match_expansion_lease,
    claim_match_data,
    complete_match_data,
    fail_match_data,
    renew_match_data_lease,
    claim_timeline,
    complete_timeline,
    fail_timeline,
    renew_timeline_lease,
)


TEST_IDS = {
    "expansion": "POSTGRES_QUEUE_TEST_EXPANSION",
    "expired": "POSTGRES_QUEUE_TEST_EXPIRED",
    "data_retry": "POSTGRES_QUEUE_TEST_DATA_RETRY",
    "independent": "POSTGRES_QUEUE_TEST_INDEPENDENT",
}

TEST_MATCH_IDS = list(TEST_IDS.values())

TEST_REGIONS = ["sea", "asia", "europe", "americas"]


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def get_expansion_state(match_id):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT expansion_status, expansion_attempts
                FROM matches
                WHERE match_id = %s
                """,
                (match_id,),
            )
            return cursor.fetchone()


def get_processing_state(match_id):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    match_data_status,
                    match_data_attempts,
                    timeline_status,
                    timeline_attempts
                FROM match_processing
                WHERE match_id = %s
                """,
                (match_id,),
            )
            return cursor.fetchone()


def prepare_test_records():
    """
    Create isolated synthetic matches.

    Refuses to run if existing active match jobs are present.
    This prevents the tests from accidentally claiming real work.
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:

            # Do not run alongside real pending/in-progress work.
            cursor.execute(
                """
                SELECT
                    (
                        SELECT COUNT(*)
                        FROM matches
                        WHERE expansion_status IN (
                            'pending', 'in_progress'
                        )
                    ) AS active_expansion,

                    (
                        SELECT COUNT(*)
                        FROM match_processing
                        WHERE match_data_status IN (
                            'pending', 'in_progress'
                        )
                    ) AS active_match_data,

                    (
                        SELECT COUNT(*)
                        FROM match_processing
                        WHERE timeline_status IN (
                            'pending', 'in_progress'
                        )
                    ) AS active_timeline
                """
            )

            active_counts = cursor.fetchone()

            if any(active_counts):
                raise RuntimeError(
                    "Active match jobs already exist. "
                    f"Refusing to run tests: {active_counts}"
                )

            # Do not overwrite existing test identities.
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM matches
                WHERE match_id = ANY(%s)
                """,
                (TEST_MATCH_IDS,),
            )

            if cursor.fetchone()[0] != 0:
                raise RuntimeError(
                    "Synthetic match records already exist. "
                    "Clean them up before running the tests."
                )

            expired_token = uuid4()

            # Create four synthetic matches.
            cursor.execute(
                """
                INSERT INTO matches (
                    match_id,
                    routing_region,
                    expansion_status,
                    expansion_attempts,
                    expansion_lease_token,
                    expansion_lease_expires_at
                )
                VALUES
                    (%s, 'sea', 'pending', 0, NULL, NULL),

                    (%s, 'asia', 'in_progress', 1, %s,
                        CURRENT_TIMESTAMP - INTERVAL '1 minute'),

                    (%s, 'europe', 'legacy_unknown', 0, NULL, NULL),

                    (%s, 'americas', 'legacy_unknown', 0, NULL, NULL)
                """,
                (
                    TEST_IDS["expansion"],
                    TEST_IDS["expired"],
                    expired_token,
                    TEST_IDS["data_retry"],
                    TEST_IDS["independent"],
                ),
            )

            # Create processing records for the last two matches.
            cursor.execute(
                """
                INSERT INTO match_processing (
                    match_id,
                    match_data_status,
                    timeline_status
                )
                VALUES
                    (%s, 'pending', 'legacy_unknown'),
                    (%s, 'pending', 'pending')
                """,
                (
                    TEST_IDS["data_retry"],
                    TEST_IDS["independent"],
                ),
            )

    return expired_token


def test_expansion_concurrency():
    print("\n1. Testing match expansion concurrency...")

    barrier = Barrier(2)

    def worker():
        barrier.wait(timeout=10)
        return claim_match_expansion("sea")

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(worker)
            for _ in range(2)
        ]

        results = [future.result() for future in futures]

    claimed = [
        result
        for result in results
        if result is not None
    ]

    check(
        len(claimed) == 1,
        f"Expected one successful claim, got {len(claimed)}",
    )

    record = claimed[0]

    check(
        record["match_id"] == TEST_IDS["expansion"],
        "Unexpected match was claimed",
    )

    print("   PASS: only one worker claimed the expansion job")

    return record


def test_expansion_retry_and_completion(record):
    print("\n2. Testing expansion lease and retry...")

    match_id = record["match_id"]
    token = record["lease_token"]
    stale_token = uuid4()

    check(
        not complete_match_expansion(match_id, stale_token),
        "Stale expansion token was accepted",
    )

    check(
        renew_match_expansion_lease(
            match_id,
            token,
            lease_seconds=300,
        ),
        "Expansion lease renewal failed",
    )

    # First attempt fails and returns to pending.
    check(
        fail_match_expansion(
            match_id,
            token,
            "Synthetic expansion failure",
            max_attempts=2,
            retry_delay_seconds=0,
        ),
        "First expansion failure update failed",
    )

    status, attempts = get_expansion_state(match_id)

    check(status == "pending", "Expansion did not return to pending")
    check(attempts == 1, "First expansion attempt count incorrect")

    # Second attempt can complete.
    second = claim_match_expansion(
        "sea",
        max_attempts=2,
    )

    check(second is not None, "Expansion retry claim failed")
    check(second["match_id"] == match_id, "Wrong expansion retry claimed")
    check(second["attempt_count"] == 2, "Expansion retry count incorrect")

    check(
        complete_match_expansion(
            match_id,
            second["lease_token"],
        ),
        "Valid expansion completion failed",
    )

    status, attempts = get_expansion_state(match_id)

    check(status == "completed", "Expansion was not completed")
    check(attempts == 2, "Final expansion attempt count incorrect")

    print("   PASS: stale token rejected")
    print("   PASS: lease renewal succeeded")
    print("   PASS: failure and retry succeeded")
    print("   PASS: valid completion succeeded")


def test_expired_expansion(old_token):
    print("\n3. Testing expired expansion recovery...")

    record = claim_match_expansion(
        "asia",
        max_attempts=3,
    )

    check(record is not None, "Expired expansion was not reclaimed")

    check(
        record["match_id"] == TEST_IDS["expired"],
        "Wrong expired match was reclaimed",
    )

    check(
        record["attempt_count"] == 2,
        "Expired expansion attempt count incorrect",
    )

    check(
        record["lease_token"] != old_token,
        "Expired expansion retained its old token",
    )

    check(
        not complete_match_expansion(
            record["match_id"],
            old_token,
        ),
        "Old expansion worker was incorrectly accepted",
    )

    check(
        complete_match_expansion(
            record["match_id"],
            record["lease_token"],
        ),
        "Reclaimed expansion could not be completed",
    )

    print("   PASS: expired expansion reclaimed with a new token")


def test_match_data_retry():
    print("\n4. Testing match metadata processing...")

    match_id = TEST_IDS["data_retry"]

    first = claim_match_data(
        "europe",
        max_attempts=2,
    )

    check(first is not None, "Match metadata claim failed")
    check(first["match_id"] == match_id, "Wrong metadata job claimed")

    stale_token = uuid4()

    check(
        not complete_match_data(match_id, stale_token),
        "Stale metadata token was accepted",
    )

    check(
        renew_match_data_lease(
            match_id,
            first["lease_token"],
            lease_seconds=300,
        ),
        "Metadata lease renewal failed",
    )

    check(
        fail_match_data(
            match_id,
            first["lease_token"],
            "Synthetic metadata failure",
            max_attempts=2,
            retry_delay_seconds=0,
        ),
        "First metadata failure update failed",
    )

    data_status, data_attempts, _, _ = get_processing_state(match_id)

    check(data_status == "pending", "Metadata did not return to pending")
    check(data_attempts == 1, "Metadata attempt count incorrect")

    second = claim_match_data(
        "europe",
        max_attempts=2,
    )

    check(second is not None, "Metadata retry claim failed")
    check(second["match_id"] == match_id, "Wrong metadata retry claimed")
    check(second["attempt_count"] == 2, "Metadata retry count incorrect")

    check(
        fail_match_data(
            match_id,
            second["lease_token"],
            "Synthetic final metadata failure",
            max_attempts=2,
            retry_delay_seconds=0,
        ),
        "Final metadata failure update failed",
    )

    data_status, data_attempts, _, _ = get_processing_state(match_id)

    check(data_status == "failed", "Metadata should be failed")
    check(data_attempts == 2, "Final metadata attempt count incorrect")

    print("   PASS: stale metadata token rejected")
    print("   PASS: metadata lease renewal succeeded")
    print("   PASS: metadata retry and maximum attempts enforced")


def test_processing_stages_are_independent():
    print("\n5. Testing metadata/timeline independence...")

    match_id = TEST_IDS["independent"]

    # Claim metadata while the timeline remains pending.
    data = claim_match_data("americas")

    check(data is not None, "Metadata claim failed")
    check(data["match_id"] == match_id, "Wrong metadata job claimed")

    data_status, _, timeline_status, _ = get_processing_state(match_id)

    check(data_status == "in_progress", "Metadata was not claimed")
    check(timeline_status == "pending", "Timeline changed unexpectedly")

    check(
        renew_match_data_lease(
            match_id,
            data["lease_token"],
            lease_seconds=300,
        ),
        "Independent metadata lease renewal failed",
    )

    check(
        complete_match_data(
            match_id,
            data["lease_token"],
        ),
        "Metadata completion failed",
    )

    data_status, _, timeline_status, _ = get_processing_state(match_id)

    check(data_status == "completed", "Metadata was not completed")
    check(timeline_status == "pending", "Timeline was changed by metadata")

    print("   PASS: metadata completed independently of timeline")

    # Now claim the timeline.
    timeline = claim_timeline("americas")

    check(timeline is not None, "Timeline claim failed")
    check(timeline["match_id"] == match_id, "Wrong timeline job claimed")

    data_status, _, timeline_status, _ = get_processing_state(match_id)

    check(data_status == "completed", "Metadata status changed")
    check(timeline_status == "in_progress", "Timeline was not claimed")

    stale_token = uuid4()

    check(
        not complete_timeline(match_id, stale_token),
        "Stale timeline token was accepted",
    )

    check(
        renew_timeline_lease(
            match_id,
            timeline["lease_token"],
            lease_seconds=300,
        ),
        "Timeline lease renewal failed",
    )

    # First timeline attempt fails.
    check(
        fail_timeline(
            match_id,
            timeline["lease_token"],
            "Synthetic timeline failure",
            max_attempts=2,
            retry_delay_seconds=0,
        ),
        "First timeline failure update failed",
    )

    data_status, _, timeline_status, timeline_attempts = (
        get_processing_state(match_id)
    )

    check(data_status == "completed", "Timeline failure changed metadata")
    check(timeline_status == "pending", "Timeline did not return to pending")
    check(timeline_attempts == 1, "Timeline attempt count incorrect")

    # Retry timeline and complete successfully.
    second = claim_timeline(
        "americas",
        max_attempts=2,
    )

    check(second is not None, "Timeline retry claim failed")
    check(second["match_id"] == match_id, "Wrong timeline retry claimed")
    check(second["attempt_count"] == 2, "Timeline retry count incorrect")

    check(
        complete_timeline(
            match_id,
            second["lease_token"],
        ),
        "Timeline completion failed",
    )

    data_status, _, timeline_status, timeline_attempts = (
        get_processing_state(match_id)
    )

    check(data_status == "completed", "Metadata status changed unexpectedly")
    check(timeline_status == "completed", "Timeline was not completed")
    check(timeline_attempts == 2, "Final timeline attempt count incorrect")

    print("   PASS: stale timeline token rejected")
    print("   PASS: timeline lease renewal succeeded")
    print("   PASS: timeline retry succeeded")
    print("   PASS: metadata and timeline states remained independent")


def neutralise_test_records():
    """
    Remove all synthetic records from active queues.

    Records are left as legacy_unknown until manually deleted
    using the postgres administrative account.
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:

            cursor.execute(
                """
                UPDATE matches
                SET
                    expansion_status = 'legacy_unknown',
                    expansion_lease_token = NULL,
                    expansion_lease_expires_at = NULL
                WHERE match_id = ANY(%s)
                """,
                (TEST_MATCH_IDS,),
            )

            cursor.execute(
                """
                UPDATE match_processing
                SET
                    match_data_status = 'legacy_unknown',
                    timeline_status = 'legacy_unknown',
                    match_data_lease_token = NULL,
                    timeline_lease_token = NULL,
                    match_data_lease_expires_at = NULL,
                    timeline_lease_expires_at = NULL
                WHERE match_id = ANY(%s)
                """,
                (TEST_MATCH_IDS,),
            )


def main():
    print("PostgreSQL match queue tests")

    prepared = False

    try:
        old_token = prepare_test_records()
        prepared = True

        expansion = test_expansion_concurrency()

        test_expansion_retry_and_completion(expansion)
        test_expired_expansion(old_token)
        test_match_data_retry()
        test_processing_stages_are_independent()

        print("\nALL MATCH QUEUE TESTS PASSED")

    finally:
        if prepared:
            neutralise_test_records()
            print("\nSynthetic match records neutralised.")
            print("Run the cleanup command supplied separately.")


if __name__ == "__main__":
    main()
