
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import src.parquet_writer as writer


def count_rows(folder):
    paths = Path(writer.DATA_DIR, folder).glob("sea_part_*.parquet")
    return sum(pq.read_table(path).num_rows for path in paths)


def run_tests():
    original_data_dir = writer.DATA_DIR

    with TemporaryDirectory() as temp_dir:
        writer.DATA_DIR = temp_dir

        try:
            writer.ensure_data_dir()

            # Test 1: Retrying a fully saved match-data batch.
            match_1 = [{"match_id": "TEST_MATCH_1", "game_id": 1}]
            participant_1 = [
                {"match_id": "TEST_MATCH_1", "participant_id": 1}
            ]

            writer.save_match_data_batch(
                match_1, participant_1, 0, "sea"
            )

            result = writer.save_match_data_batch(
                match_1, participant_1, 1, "sea",
                check_existing=True,
            )

            assert result == {
                "matches_written": 0,
                "participants_written": 0,
            }
            assert count_rows("matches") == 1
            assert count_rows("participants") == 1
            print("PASS: complete match-data retry creates no duplicates")

            # Test 2: Match file exists, participant file is missing.
            match_2 = [{"match_id": "TEST_MATCH_2", "game_id": 2}]
            participant_2 = [
                {"match_id": "TEST_MATCH_2", "participant_id": 1}
            ]

            writer.write_parquet_batch(
                match_2, "matches", 2, "sea"
            )

            result = writer.save_match_data_batch(
                match_2, participant_2, 3, "sea",
                check_existing=True,
            )

            assert result == {
                "matches_written": 0,
                "participants_written": 1,
            }
            assert count_rows("matches") == 2
            assert count_rows("participants") == 2
            print("PASS: partial match-data retry writes only missing participants")

            # Test 3: Retrying a fully saved timeline batch.
            snapshot_1 = [{
                "match_id": "TEST_MATCH_1",
                "timestamp": 0,
                "participant_id": 1,
            }]
            event_1 = [{
                "match_id": "TEST_MATCH_1",
                "timestamp": 1000,
                "event_type": "ITEM_PURCHASED",
            }]

            writer.save_timeline_batch(
                snapshot_1, event_1, 0, "sea"
            )

            result = writer.save_timeline_batch(
                snapshot_1, event_1, 1, "sea",
                check_existing=True,
            )

            assert result == {
                "snapshots_written": 0,
                "events_written": 0,
            }
            assert count_rows("snapshots") == 1
            assert count_rows("events") == 1
            print("PASS: complete timeline retry creates no duplicates")

            # Test 4: Snapshot file exists, event file is missing.
            snapshot_2 = [{
                "match_id": "TEST_MATCH_2",
                "timestamp": 0,
                "participant_id": 1,
            }]
            event_2 = [{
                "match_id": "TEST_MATCH_2",
                "timestamp": 2000,
                "event_type": "CHAMPION_KILL",
            }]

            writer.write_parquet_batch(
                snapshot_2, "snapshots", 2, "sea"
            )

            result = writer.save_timeline_batch(
                snapshot_2, event_2, 3, "sea",
                check_existing=True,
            )

            assert result == {
                "snapshots_written": 0,
                "events_written": 1,
            }
            assert count_rows("snapshots") == 2
            assert count_rows("events") == 2
            print("PASS: partial timeline retry writes only missing events")

            print("\nALL RETRY TESTS PASSED")

        finally:
            writer.DATA_DIR = original_data_dir


if __name__ == "__main__":
    run_tests()
