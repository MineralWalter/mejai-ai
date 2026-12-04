
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from src.validation.parquet_validator import (
    EXPECTED_COLUMNS,
    validate_match_data_batch,
    validate_timeline_batch,
)


def write_dataset(data_dir, dataset, batch_id, rows):
    """Write test rows using the expected dataset columns."""

    folder = Path(data_dir) / dataset
    folder.mkdir(parents=True, exist_ok=True)

    columns = EXPECTED_COLUMNS[dataset]

    complete_rows = [
        {column: row.get(column) for column in columns}
        for row in rows
    ]

    table = pa.Table.from_pylist(complete_rows)

    path = folder / f"sea_part_{batch_id:05d}.parquet"
    pq.write_table(table, path)


def create_match_data(data_dir, batch_id, participant_match_id=None):
    match_id = "VN2_VALIDATION_TEST"

    write_dataset(
        data_dir,
        "matches",
        batch_id,
        [{"match_id": match_id, "game_id": 123}],
    )

    participant_rows = []

    for participant_id in range(1, 11):
        participant_rows.append({
            "match_id": participant_match_id or match_id,
            "participant_id": participant_id,
            "puuid": f"test-puuid-{participant_id}",
        })

    write_dataset(
        data_dir,
        "participants",
        batch_id,
        participant_rows,
    )


def create_timeline(data_dir, batch_id, participant_count=10):
    match_id = "VN2_VALIDATION_TEST"

    snapshots = []

    # Two frames, with the requested number of participants per frame.
    for timestamp in [0, 60000]:
        for participant_id in range(1, participant_count + 1):
            snapshots.append({
                "match_id": match_id,
                "timestamp": timestamp,
                "participant_id": participant_id,
                "current_gold": 500,
                "total_gold": 500,
                "level": 1,
                "xp": 0,
            })

    write_dataset(
        data_dir,
        "snapshots",
        batch_id,
        snapshots,
    )

    events = [
        {
            "match_id": match_id,
            "timestamp": 30000,
            "event_type": "ITEM_PURCHASED",
            "participant_id": 1,
            "item_id": 1001,
        },
        {
            "match_id": match_id,
            "timestamp": 45000,
            "event_type": "CHAMPION_KILL",
            "killer_id": 1,
            "victim_id": 2,
        },
    ]

    write_dataset(
        data_dir,
        "events",
        batch_id,
        events,
    )


def test_valid_match_data(data_dir):
    create_match_data(data_dir, 1)

    report = validate_match_data_batch(
        "sea", 1, data_dir
    )

    assert report.status == "PASS", report.to_dict()

    print("PASS: valid match-data batch")


def test_unknown_participant_match(data_dir):
    create_match_data(
        data_dir,
        2,
        participant_match_id="VN2_UNKNOWN_MATCH",
    )

    report = validate_match_data_batch(
        "sea", 2, data_dir
    )

    assert report.status == "FAIL", report.to_dict()

    print("PASS: unknown participant match reference detected")


def test_valid_timeline(data_dir):
    create_timeline(data_dir, 3)

    report = validate_timeline_batch(
        "sea", 3, data_dir
    )

    assert report.status == "PASS", report.to_dict()

    print("PASS: valid timeline batch")


def test_incomplete_snapshot_coverage(data_dir):
    create_timeline(
        data_dir,
        4,
        participant_count=9,
    )

    report = validate_timeline_batch(
        "sea", 4, data_dir
    )

    assert report.status == "WARNING", report.to_dict()

    print("PASS: unusual snapshot coverage detected as warning")


def run_tests():
    with TemporaryDirectory() as temp_dir:
        test_valid_match_data(temp_dir)
        test_unknown_participant_match(temp_dir)
        test_valid_timeline(temp_dir)
        test_incomplete_snapshot_coverage(temp_dir)

    print("\nALL PARQUET VALIDATOR TESTS PASSED")


if __name__ == "__main__":
    run_tests()
