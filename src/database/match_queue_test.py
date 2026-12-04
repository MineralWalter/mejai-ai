
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

from src.database.postgres_client import get_connection

from src.database.match_queue import (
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
    "concurrent": "POSTGRES_MATCH_TEST_CONCURRENT",
    "expired": "POSTGRES_MATCH_TEST_EXPIRED",
    "data_retry": "POSTGRES_MATCH_TEST_DATA_RETRY",
    "independent": "POSTGRES_MATCH_TEST_INDEPENDENT",
    "region_scope": "POSTGRES_MATCH_TEST_REGION_SCOPE",
}

TEST_MATCH_IDS = list(TEST_IDS.values())


def check(condition, message):
    if not condition:
        raise AssertionError(message)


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
    """Create isolated synthetic matches and refuse to run alongside active jobs."""

    with get_connection() as connection:
        with connection.cursor() as cursor:

            # Avoid accidentally claiming real work.
            cursor.execute(
                """
                SELECT
                    (
                        SELECT COUNT(*)
                        FROM match_processing
                        WHERE match_data_status IN ('pending', 'in_progress')
                    ),
                    (
                        SELECT COUNT(*)
                        FROM match_processing
                        WHERE timeline_status IN ('pending', 'in_progress')
                    )
                """
            )

            active_counts = cursor.fetchone()

            if any(active_counts):
                raise RuntimeError(
                    "Active match-processing jobs already exist. "
                    f"Refusing to run tests: {active_counts}"
                )

            # Never overwrite existing synthetic records.
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM matches
                WHERE match_id = ANY(%s)
                """,
                (TEST_MATCH_IDS,),
            )

            if cursor.fetchone()[0]:
                raise RuntimeError(
                    "Synthetic match records already exist. "
                    "Clean them up before running the tests."
                )

            expired_token = uuid4()

            # Create five matches in separate regions.
            # Expansion columns remain in the existing schema for now.
            cursor.execute(
                """
                INSERT INTO matches (
                    match_id,
                    routing_region
                )
                VALUES
                    (%s, 'sea'),
                    (%s, 'asia'),
                    (%s, 'europe'),
                    (%s, 'americas'),
                    (%s, 'asia')
                """,
                (
                    TEST_IDS["concurrent"],
                    TEST_IDS["expired"],
                    TEST_IDS["data_retry"],
                    TEST_IDS["independent"],
                    TEST_IDS["region_scope"],
                ),
            )

            cursor.execute(
                """
                INSERT INTO match_processing (
                    match_id,
                    match_data_status,
                    timeline_status
                )
                VALUES
                    (%s, 'pending', 'legacy_unknown'),
                    (%s, 'in_progress', 'legacy_unknown'),
                    (%s, 'pending', 'legacy_unknown'),
                    (%s, 'pending', 'pending'),
                    (%s, 'pending', 'pending')
                """,
                (
                    TEST_IDS["concurrent"],
                    TEST_IDS["expired"],
                    TEST_IDS["data_retry"],
                    TEST_IDS["independent"],
                    TEST_IDS["region_scope"],
                ),
            )

            # Simulate a match-data job whose worker lease has expired.
            cursor.execute(
                """
                UPDATE match_processing
                SET
                    match_data_attempts = 1,
                    match_data_lease_token = %s,
                    match_data_lease_expires_at =
                        CURRENT_TIMESTAMP - INTERVAL '1 minute'
                WHERE match_id = %s
                """,
                (expired_token, TEST_IDS["expired"]),
            )

            # Make the Asia metadata and timeline jobs exhausted.
            # Other regions must not modify these during their claims.
            cursor.execute(
                """
                UPDATE match_processing
                SET
                    match_data_attempts = 5,
                    timeline_attempts = 5
                WHERE match_id = %s
                """,
                (TEST_IDS["region_scope"],),
            )

    return expired_token


def test_match_data_concurrency():
    print("\n1. Testing match-data concurrency and regional isolation...")

    barrier = Barrier(2)

    def worker():
        barrier.wait(timeout=10)
        return claim_match_data("sea")

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(worker) for _ in range(2)]
        results = [future.result() for future in futures]

    claimed = [result for result in results if result is not None]

    check(
        len(claimed) == 1,
        f"Expected one successful claim, got {len(claimed)}",
    )

    record = claimed[0]

    check(
        record["match_id"] == TEST_IDS["concurrent"],
        "Unexpected match was claimed",
    )

    # A SEA worker must not modify the exhausted Asia metadata job.
    scope_state = get_processing_state(TEST_IDS["region_scope"])

    check(
        scope_state[0] == "pending",
        "SEA claim incorrectly changed the exhausted Asia metadata job",
    )
    check(
        scope_state[1] == 5,
        "SEA claim incorrectly changed the Asia metadata attempt count",
    )

    print("   PASS: only one worker claimed the match")
    print("   PASS: exhausted metadata jobs in other regions were unchanged")

    return record


def test_match_data_retry():
    print("\n2. Testing match-data lease, retry and failure limits...")

    match_id = TEST_IDS["data_retry"]

    first = claim_match_data("europe", max_attempts=2)

    check(first is not None, "Match-data claim failed")
    check(first["match_id"] == match_id, "Wrong match-data job claimed")

    # A Europe worker must not modify the exhausted Asia metadata job.
    scope_state = get_processing_state(TEST_IDS["region_scope"])

    check(
        scope_state[0] == "pending",
        "Europe claim incorrectly changed the exhausted Asia metadata job",
    )

    check(
        not complete_match_data(match_id, uuid4()),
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
    check(data_attempts == 1, "First metadata attempt count incorrect")

    second = claim_match_data("europe", max_attempts=2)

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
    print("   PASS: lease renewal succeeded")
    print("   PASS: first failure returned the job to pending")
    print("   PASS: maximum attempts correctly enforced")


def test_expired_match_data(old_token):
    print("\n3. Testing expired match-data lease recovery...")

    record = claim_match_data("asia", max_attempts=3)

    check(record is not None, "Expired metadata job was not reclaimed")
    check(
        record["match_id"] == TEST_IDS["expired"],
        "Wrong match was reclaimed",
    )
    check(
        record["attempt_count"] == 2,
        "Metadata attempt count after recovery is incorrect",
    )
    check(
        record["lease_token"] != old_token,
        "Old lease token was retained",
    )

    check(
        not complete_match_data(record["match_id"], old_token),
        "Old worker token was incorrectly accepted",
    )

    check(
        complete_match_data(record["match_id"], record["lease_token"]),
        "Reclaimed metadata job could not be completed",
    )

    print("   PASS: expired lease reclaimed with a new token")
    print("   PASS: old worker token rejected")
    print("   PASS: reclaimed job completed successfully")


def test_timeline_independence():
    print("\n4. Testing metadata/timeline independence and timeline isolation...")

    match_id = TEST_IDS["independent"]

    # Complete metadata first.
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
        "Metadata lease renewal failed",
    )

    check(
        complete_match_data(match_id, data["lease_token"]),
        "Metadata completion failed",
    )

    data_status, _, timeline_status, _ = get_processing_state(match_id)

    check(data_status == "completed", "Metadata was not completed")
    check(timeline_status == "pending", "Metadata completion changed timeline")

    print("   PASS: metadata completed independently of timeline")

    # Claim the separate timeline job.
    timeline = claim_timeline("americas")

    check(timeline is not None, "Timeline claim failed")
    check(timeline["match_id"] == match_id, "Wrong timeline job claimed")

    # An Americas worker must not modify the exhausted Asia timeline job.
    scope_state = get_processing_state(TEST_IDS["region_scope"])

    check(
        scope_state[2] == "pending",
        "Americas claim incorrectly changed the exhausted Asia timeline job",
    )
    check(
        scope_state[3] == 5,
        "Americas claim incorrectly changed the Asia timeline attempt count",
    )

    data_status, _, timeline_status, _ = get_processing_state(match_id)

    check(data_status == "completed", "Metadata status changed")
    check(timeline_status == "in_progress", "Timeline was not claimed")

    check(
        not complete_timeline(match_id, uuid4()),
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

    data_status, _, timeline_status, timeline_attempts = get_processing_state(
        match_id
    )

    check(data_status == "completed", "Timeline failure changed metadata")
    check(timeline_status == "pending", "Timeline did not return to pending")
    check(timeline_attempts == 1, "Timeline attempt count incorrect")

    second = claim_timeline("americas", max_attempts=2)

    check(second is not None, "Timeline retry claim failed")
    check(second["match_id"] == match_id, "Wrong timeline retry claimed")
    check(second["attempt_count"] == 2, "Timeline retry count incorrect")

    check(
        complete_timeline(match_id, second["lease_token"]),
        "Timeline completion failed",
    )

    data_status, _, timeline_status, timeline_attempts = get_processing_state(
        match_id
    )

    check(data_status == "completed", "Metadata status changed unexpectedly")
    check(timeline_status == "completed", "Timeline was not completed")
    check(timeline_attempts == 2, "Final timeline attempt count incorrect")

    print("   PASS: stale timeline token rejected")
    print("   PASS: timeline lease renewal succeeded")
    print("   PASS: timeline retry succeeded")
    print("   PASS: metadata and timeline remained independent")
    print("   PASS: exhausted timeline jobs in other regions were unchanged")


def neutralise_test_records():
    """Move synthetic records out of the active queues before manual deletion."""

    with get_connection() as connection:
        with connection.cursor() as cursor:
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

        test_match_data_concurrency()
        test_match_data_retry()
        test_expired_match_data(old_token)
        test_timeline_independence()

        print("\nALL MATCH QUEUE TESTS PASSED")

    finally:
        if prepared:
            neutralise_test_records()
            print("\nSynthetic match records neutralised.")
            print("Run the cleanup command supplied separately.")


if __name__ == "__main__":
    main()
