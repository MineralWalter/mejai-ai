
from unittest.mock import patch

import src.api.match_data_worker as match_worker
import src.api.timeline_worker as timeline_worker


def test_match_data_worker(attempt_count, expected):
    match_id = "VN2_WORKER_RETRY_TEST"

    job = {
        "match_id": match_id,
        "lease_token": "test-token",
        "attempt_count": attempt_count,
    }

    result = {
        "match": {"match_id": match_id},
        "participants": [
            {"match_id": match_id, "puuid": "test-player"}
        ],
    }

    with (
        patch.object(match_worker, "claim_match_data", return_value=job),
        patch.object(match_worker, "process_match_data", return_value=result),
        patch.object(match_worker, "register_discovered_players", return_value=1),
        patch.object(match_worker, "next_match_data_batch_id", return_value=999),
        patch.object(match_worker, "save_match_data_batch") as save,
        patch.object(match_worker, "complete_match_data", return_value=True),
    ):
        output = match_worker.run_region("sea", batch_size=1)

        assert output["saved"] == 1
        assert output["failed"] == 0
        save.assert_called_once()
        assert save.call_args.kwargs["check_existing"] is expected

    print(f"PASS: match-data attempt {attempt_count}")


def test_timeline_worker(attempt_count, expected):
    match_id = "VN2_WORKER_RETRY_TEST"

    job = {
        "match_id": match_id,
        "lease_token": "test-token",
        "attempt_count": attempt_count,
    }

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

    with (
        patch.object(timeline_worker, "claim_timeline", return_value=job),
        patch.object(timeline_worker, "process_timeline", return_value=result),
        patch.object(timeline_worker, "next_timeline_batch_id", return_value=999),
        patch.object(timeline_worker, "save_timeline_batch") as save,
        patch.object(timeline_worker, "complete_timeline", return_value=True),
    ):
        output = timeline_worker.run_region("sea", max_jobs=1)

        assert output["completed"] == 1
        assert output["failed"] == 0
        save.assert_called_once()
        assert save.call_args.kwargs["check_existing"] is expected

    print(f"PASS: timeline attempt {attempt_count}")


def run_tests():
    test_match_data_worker(1, False)
    test_match_data_worker(2, True)

    test_timeline_worker(1, False)
    test_timeline_worker(2, True)

    print("\nALL WORKER RETRY TESTS PASSED")


if __name__ == "__main__":
    run_tests()
