import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import parquet_writer


class ParquetBatchWriterTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir_patch = patch.object(
            parquet_writer, "DATA_DIR", self.temp_dir.name
        )
        self.data_dir_patch.start()

    def tearDown(self):
        self.data_dir_patch.stop()
        self.temp_dir.cleanup()

    def test_empty_tables_are_recorded_in_manifest(self):
        manifest = parquet_writer.save_match_batch(
            matches=[{"match_id": "VN2_123"}],
            participants=[],
            snapshots=[],
            events=[],
            batch_id=0,
            lane="sea",
            expected_match_count=1,
            expected_match_ids=["VN2_123"],
        )

        self.assertTrue(manifest["complete"])
        self.assertEqual(
            manifest["row_counts"],
            {
                "matches": 1,
                "participants": 0,
                "snapshots": 0,
                "events": 0,
            },
        )
        self.assertTrue(
            parquet_writer.is_batch_complete("sea", 0, ["VN2_123"])
        )

        manifest_path = Path(
            parquet_writer.batch_manifest_path("sea", 0)
        )
        self.assertTrue(manifest_path.exists())
        with manifest_path.open(encoding="utf-8") as file:
            saved_manifest = json.load(file)
        self.assertEqual(saved_manifest["row_counts"]["events"], 0)

    def test_failed_match_keeps_batch_incomplete(self):
        manifest = parquet_writer.save_match_batch(
            matches=[{"match_id": "VN2_123"}],
            participants=[],
            snapshots=[],
            events=[],
            batch_id=1,
            lane="sea",
            expected_match_count=2,
            expected_match_ids=["VN2_123", "VN2_456"],
            failed_match_ids=["VN2_456"],
        )

        self.assertFalse(manifest["complete"])
        self.assertFalse(
            parquet_writer.is_batch_complete(
                "sea", 1, ["VN2_123", "VN2_456"]
            )
        )

    def test_missing_timeline_is_recorded_without_reprocessing_batch(self):
        manifest = parquet_writer.save_match_batch(
            matches=[{"match_id": "VN2_123"}],
            participants=[],
            snapshots=[],
            events=[],
            batch_id=2,
            lane="sea",
            expected_match_count=1,
            expected_match_ids=["VN2_123"],
            timeline_missing_match_ids=["VN2_123"],
        )

        self.assertTrue(manifest["complete"])
        self.assertFalse(manifest["data_complete"])
        self.assertEqual(manifest["status"], "complete_with_timeline_gaps")
        self.assertTrue(
            parquet_writer.is_batch_complete("sea", 2, ["VN2_123"])
        )

    def test_zero_row_retry_removes_stale_table_file(self):
        parquet_writer.save_match_batch(
            matches=[{"match_id": "VN2_123"}],
            participants=[{"match_id": "VN2_123", "participant_id": 1}],
            snapshots=[],
            events=[{"match_id": "VN2_123", "event_type": "ITEM_PURCHASED"}],
            batch_id=3,
            lane="sea",
            expected_match_count=1,
            expected_match_ids=["VN2_123"],
        )

        events_path = (
            Path(self.temp_dir.name)
            / "events"
            / "sea_part_00003.parquet"
        )
        self.assertTrue(events_path.exists())

        parquet_writer.save_match_batch(
            matches=[{"match_id": "VN2_123"}],
            participants=[],
            snapshots=[],
            events=[],
            batch_id=3,
            lane="sea",
            expected_match_count=1,
            expected_match_ids=["VN2_123"],
        )

        self.assertFalse(events_path.exists())
        self.assertTrue(
            parquet_writer.is_batch_complete("sea", 3, ["VN2_123"])
        )

    def test_interrupted_rewrite_does_not_fall_back_to_legacy_file_check(self):
        parquet_writer.save_match_batch(
            matches=[{"match_id": "VN2_123"}],
            participants=[{"match_id": "VN2_123"}],
            snapshots=[{"match_id": "VN2_123"}],
            events=[{"match_id": "VN2_123"}],
            batch_id=5,
            lane="sea",
            expected_match_count=1,
            expected_match_ids=["VN2_123"],
        )
        self.assertTrue(
            parquet_writer.is_batch_complete("sea", 5, ["VN2_123"])
        )

        with patch.object(
            parquet_writer.pd.DataFrame,
            "to_parquet",
            side_effect=RuntimeError("simulated rewrite failure"),
        ):
            with self.assertRaises(RuntimeError):
                parquet_writer.save_match_batch(
                    matches=[{"match_id": "VN2_123"}],
                    participants=[{"match_id": "VN2_123"}],
                    snapshots=[{"match_id": "VN2_123"}],
                    events=[{"match_id": "VN2_123"}],
                    batch_id=5,
                    lane="sea",
                    expected_match_count=1,
                    expected_match_ids=["VN2_123"],
                )

        # All four prior files still exist, but the in-progress manifest
        # prevents the interrupted rewrite from being skipped next run.
        for table in parquet_writer.TABLES:
            path = Path(self.temp_dir.name) / table / "sea_part_00005.parquet"
            self.assertTrue(path.exists())
        self.assertFalse(
            parquet_writer.is_batch_complete("sea", 5, ["VN2_123"])
        )

    def test_completed_batch_is_not_skipped_when_match_ids_change(self):
        parquet_writer.save_match_batch(
            matches=[{"match_id": "VN2_123"}],
            participants=[],
            snapshots=[],
            events=[],
            batch_id=6,
            lane="sea",
            expected_match_count=1,
            expected_match_ids=["VN2_123"],
        )

        self.assertTrue(
            parquet_writer.is_batch_complete("sea", 6, ["VN2_123"])
        )
        self.assertFalse(
            parquet_writer.is_batch_complete("sea", 6, ["VN2_456"])
        )

    def test_failed_parquet_write_leaves_incomplete_manifest(self):
        with patch.object(
            parquet_writer.pd.DataFrame,
            "to_parquet",
            side_effect=RuntimeError("simulated disk failure"),
        ):
            with self.assertRaises(RuntimeError):
                parquet_writer.save_match_batch(
                    matches=[{"match_id": "VN2_123"}],
                    participants=[],
                    snapshots=[],
                    events=[],
                    batch_id=4,
                    lane="sea",
                    expected_match_count=1,
                    expected_match_ids=["VN2_123"],
                )

        manifest_path = Path(
            parquet_writer.batch_manifest_path("sea", 4)
        )
        temp_path = (
            Path(self.temp_dir.name)
            / "matches"
            / "sea_part_00004.parquet.tmp"
        )
        self.assertTrue(manifest_path.exists())
        with manifest_path.open(encoding="utf-8") as file:
            manifest = json.load(file)
        self.assertFalse(manifest["complete"])
        self.assertEqual(manifest["status"], "writing")
        self.assertFalse(temp_path.exists())
        self.assertFalse(
            parquet_writer.is_batch_complete("sea", 4, ["VN2_123"])
        )


if __name__ == "__main__":
    unittest.main()
