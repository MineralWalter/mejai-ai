
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow.parquet as pq

import src.parquet_writer as writer
import src.api.match_data_worker as match_worker
import src.api.timeline_worker as timeline_worker


def count_rows(folder):
    paths = Path(writer.DATA_DIR, folder).glob("sea_part_*.parquet")
    return sum(pq.read_table(path).num_rows for path in paths)


def count_files(folder):
    paths = Path(writer.DATA_DIR, folder).glob("sea_part_*.parquet")
    return len(list(paths))


def test_match_data_recovery():
    match_id = "VN2_RETRY_MATCH_TEST"

    match_data = [{"match_id": match_id, "game_id": 123}]
    participants = [
        {
            "match_id": match_id,
            "participant_id": i,
            "puuid": f"test-player-{i}",
        }
        for i in range(1, 11)
    ]

    result = {
        "match": match_data[0],
        "participants": participants,
    }

    first_job = {
        "match_id": match_id,
        "lease_token": "first-token",
        "attempt_count": 1,
    }

    retry_job = {
        "match_id": match_id,
        "lease_token": "retry-token",
        "attempt_count": 2,
    }

    # First run: Parquet succeeds, but PostgreSQL completion fails.
    with (
        patch.object(match_worker, "claim_match_data", return_value=first_job),
        patch.object(match_worker, "process_match_data", return_value=result),
        patch.object(match_worker, "register_discovered_players", return_value=10),
        patch.object(match_worker, "complete_match_data", return_value=False),
    ):
        output = match_worker.run_region("sea", batch_size=1)

        assert output["saved"] == 1

    assert count_rows("matches") == 1
    assert count_rows("participants") == 10

    # Second run: the job is reclaimed with attempt_count = 2.
    with (
        patch.object(match_worker, "claim_match_data", return_value=retry_job),
        patch.object(match_worker, "process_match_data", return_value=result),
        patch.object(match_worker, "register_discovered_players", return_value=10),
        patch.object(match_worker, "complete_match_data", return_value=True),
    ):
        output = match_worker.run_region("sea", batch_size=1)

        assert output["saved"] == 1
        assert output["failed"] == 0

    # The retry must not create another copy of either dataset.
    assert count_rows("matches") == 1
    assert count_rows("participants") == 10
    assert count_files("matches") == 1
    assert count_files("participants") == 1

    print("PASS: match-data crash recovery avoids duplicate output")


def test_timeline_recovery():
    match_id = "VN2_RETRY_TIMELINE_TEST"

    result = {
        "snapshots": [
            {
                "match_id": match_id,
                "timestamp": 0,
                "participant_id": 1,
            }
        ],
        "events": [
            {
                "match_id": match_id,
                "timestamp": 1000,
                "event_type": "ITEM_PURCHASED",
            }
        ],
    }

    first_job = {
        "match_id": match_id,
        "lease_token": "first-token",
        "attempt_count": 1,
    }

    retry_job = {
        "match_id": match_id,
        "lease_token": "retry-token",
        "attempt_count": 2,
    }

    # First run: Parquet succeeds, but PostgreSQL completion fails.
    with (
        patch.object(timeline_worker, "claim_timeline", return_value=first_job),
        patch.object(timeline_worker, "process_timeline", return_value=result),
        patch.object(timeline_worker, "complete_timeline", return_value=False),
    ):
        output = timeline_worker.run_region("sea", max_jobs=1)

        assert output["saved"] == 1
        assert output["lease_lost"] == 1

    assert count_rows("snapshots") == 1
    assert count_rows("events") == 1

    # Second run: the job is reclaimed with attempt_count = 2.
    with (
        patch.object(timeline_worker, "claim_timeline", return_value=retry_job),
        patch.object(timeline_worker, "process_timeline", return_value=result),
        patch.object(timeline_worker, "complete_timeline", return_value=True),
    ):
        output = timeline_worker.run_region("sea", max_jobs=1)

        assert output["completed"] == 1
        assert output["failed"] == 0

    # No duplicate snapshots or events should have been written.
    assert count_rows("snapshots") == 1
    assert count_rows("events") == 1
    assert count_files("snapshots") == 1
    assert count_files("events") == 1

    print("PASS: timeline crash recovery avoids duplicate output")


def run_tests():
    original_data_dir = writer.DATA_DIR

    try:
        with TemporaryDirectory() as temp_dir:
            writer.DATA_DIR = temp_dir
            writer.ensure_data_dir()

            test_match_data_recovery()
            test_timeline_recovery()

        print("\nALL WORKER RECOVERY TESTS PASSED")

    finally:
        writer.DATA_DIR = original_data_dir


if __name__ == "__main__":
    run_tests()
