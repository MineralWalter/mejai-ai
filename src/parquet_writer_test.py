
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import src.parquet_writer as writer


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    original_data_dir = writer.DATA_DIR

    with TemporaryDirectory() as temp_dir:
        writer.DATA_DIR = temp_dir

        try:
            # 1. Test match-data output.
            writer.save_match_data_batch(
                matches=[
                    {"match_id": "KR_WRITER_TEST_001"}
                ],
                participants=[
                    {
                        "match_id": "KR_WRITER_TEST_001",
                        "puuid": "TEST_PUUID_001",
                    }
                ],
                batch_id=0,
                lane="sea",
            )

            match_file = (
                Path(temp_dir)
                / "matches"
                / "sea_part_00000.parquet"
            )

            participant_file = (
                Path(temp_dir)
                / "participants"
                / "sea_part_00000.parquet"
            )

            check(match_file.is_file(), "Match file was not created")
            check(participant_file.is_file(), "Participant file missing")

            check(
                writer.next_match_data_batch_id("sea") == 1,
                "Match-data batch number incorrect",
            )

            check(
                writer.next_timeline_batch_id("sea") == 0,
                "Match-data unexpectedly changed timeline numbering",
            )

            # 2. Test independent timeline output.
            writer.save_timeline_batch(
                snapshots=[
                    {
                        "match_id": "KR_WRITER_TEST_001",
                        "timestamp": 60000,
                    }
                ],
                events=[
                    {
                        "match_id": "KR_WRITER_TEST_001",
                        "event_type": "ITEM_PURCHASED",
                    }
                ],
                batch_id=0,
                lane="sea",
            )

            snapshot_file = (
                Path(temp_dir)
                / "snapshots"
                / "sea_part_00000.parquet"
            )

            event_file = (
                Path(temp_dir)
                / "events"
                / "sea_part_00000.parquet"
            )

            check(snapshot_file.is_file(), "Snapshot file missing")
            check(event_file.is_file(), "Event file missing")

            check(
                writer.next_timeline_batch_id("sea") == 1,
                "Timeline batch number incorrect",
            )

            # 3. Verify the actual Parquet contents.
            matches = pd.read_parquet(match_file)
            participants = pd.read_parquet(participant_file)

            check(
                matches.iloc[0]["match_id"] == "KR_WRITER_TEST_001",
                "Match data was not preserved",
            )

            check(
                participants.iloc[0]["puuid"] == "TEST_PUUID_001",
                "Participant data was not preserved",
            )

            # 4. Confirm existing files cannot be overwritten.
            try:
                writer.save_match_data_batch(
                    matches=[
                        {"match_id": "SHOULD_NOT_OVERWRITE"}
                    ],
                    participants=[
                        {
                            "match_id": "SHOULD_NOT_OVERWRITE",
                            "puuid": "SHOULD_NOT_OVERWRITE",
                        }
                    ],
                    batch_id=0,
                    lane="sea",
                )
            except FileExistsError:
                pass
            else:
                raise AssertionError("Existing batch was overwritten")

            check(
                pd.read_parquet(match_file).iloc[0]["match_id"]
                == "KR_WRITER_TEST_001",
                "Original Parquet file was modified",
            )

            print("PASS: match-data files written")
            print("PASS: timeline files written")
            print("PASS: independent batch numbering")
            print("PASS: Parquet contents verified")
            print("PASS: existing files protected")
            print("\nALL PARQUET WRITER TESTS PASSED")

        finally:
            writer.DATA_DIR = original_data_dir


if __name__ == "__main__":
    main()
