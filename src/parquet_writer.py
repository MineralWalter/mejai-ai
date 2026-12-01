import json
import logging
import os
from datetime import datetime, timezone

import pandas as pd


DATA_DIR = os.getenv("MEJAI_PARQUET_DIR", "data/parquet")
TABLES = ("matches", "participants", "snapshots", "events")
logger = logging.getLogger(__name__)


def ensure_data_dir():
    """Create Parquet output folders and the batch-manifest folder."""
    for folder in (*TABLES, "_manifests"):
        os.makedirs(os.path.join(DATA_DIR, folder), exist_ok=True)


def batch_manifest_path(lane: str, batch_id: int) -> str:
    return os.path.join(
        DATA_DIR,
        "_manifests",
        f"{lane}_part_{batch_id:05d}.json",
    )


def _write_manifest_atomic(path: str, manifest: dict) -> None:
    temp_path = path + ".tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
            file.write("\n")
        os.replace(temp_path, path)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def load_batch_manifest(lane: str, batch_id: int) -> dict | None:
    """Load a batch manifest; return None when this is a legacy batch."""
    path = batch_manifest_path(lane, batch_id)
    if not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read batch manifest %s: %s", path, exc)
        # An unreadable manifest must never be treated as a completed batch.
        return {"complete": False, "manifest_error": str(exc)}


def is_batch_complete(
    lane: str,
    batch_id: int,
    expected_match_ids: list[str] | None = None,
) -> bool:
    """
    Check whether a batch is complete and still represents the same match IDs.

    For legacy batches without manifests, verify the stored match IDs against
    the current batch before skipping it.
    """
    manifest = load_batch_manifest(lane, batch_id)
    matches_path = os.path.join(
        DATA_DIR, "matches", f"{lane}_part_{batch_id:05d}.parquet"
    )

    if manifest is None:
        legacy_files_exist = all(
            os.path.exists(
                os.path.join(DATA_DIR, table, f"{lane}_part_{batch_id:05d}.parquet")
            )
            for table in TABLES
        )
        if not legacy_files_exist:
            return False

        if expected_match_ids is not None:
            try:
                stored = pd.read_parquet(matches_path, columns=["match_id"])
            except Exception as exc:
                logger.warning(
                    "Could not verify legacy batch identity for %s batch %s: %s",
                    lane,
                    batch_id,
                    exc,
                )
                return False
            stored_ids = stored["match_id"].dropna().astype(str).tolist()
            if sorted(stored_ids) != sorted(expected_match_ids):
                return False

        return True

    if not manifest.get("complete", False):
        return False

    recorded_match_ids = manifest.get("expected_match_ids")
    if expected_match_ids is not None:
        if recorded_match_ids is not None:
            if sorted(recorded_match_ids) != sorted(expected_match_ids):
                return False
        else:
            # A previous manifest version did not record batch identity.
            # Verify it directly from the match table.
            try:
                stored = pd.read_parquet(matches_path, columns=["match_id"])
            except Exception as exc:
                logger.warning(
                    "Could not verify batch identity for %s batch %s: %s",
                    lane,
                    batch_id,
                    exc,
                )
                return False
            stored_ids = stored["match_id"].dropna().astype(str).tolist()
            if sorted(stored_ids) != sorted(expected_match_ids):
                return False

    row_counts = manifest.get("row_counts", {})
    for table in TABLES:
        count = row_counts.get(table)
        if count is None:
            return False

        path = os.path.join(
            DATA_DIR, table, f"{lane}_part_{batch_id:05d}.parquet"
        )
        if count > 0 and not os.path.exists(path):
            return False

    return True


def write_parquet_batch(
    data: list[dict],
    folder: str,
    batch_id: int,
    lane: str,
) -> int:
    """
    Write one table for a batch.

    Writes to a temporary file first, then replaces the final file. Empty
    tables are represented by a zero row count in the batch manifest.
    """
    if folder not in TABLES:
        raise ValueError(f"Unknown Parquet table: {folder}")

    filepath = os.path.join(
        DATA_DIR, folder, f"{lane}_part_{batch_id:05d}.parquet"
    )
    temp_path = filepath + ".tmp"
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    if not data:
        # Remove any leftover output from an earlier partial attempt.
        if os.path.exists(filepath):
            os.remove(filepath)
        return 0

    try:
        pd.DataFrame(data).to_parquet(temp_path, index=False)
        # Replacing the final file makes a retry safe after a partial batch.
        os.replace(temp_path, filepath)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise

    row_count = len(data)
    logger.info("[%s] Saved %s rows -> %s", lane, row_count, filepath)
    return row_count


def save_match_batch(
    matches: list[dict],
    participants: list[dict],
    snapshots: list[dict],
    events: list[dict],
    batch_id: int,
    lane: str,
    expected_match_count: int | None = None,
    expected_match_ids: list[str] | None = None,
    failed_match_ids: list[str] | None = None,
    timeline_missing_match_ids: list[str] | None = None,
    timeline_error_match_ids: list[str] | None = None,
) -> dict:
    """
    Save the four outputs for one batch and publish a manifest last.

    An atomic incomplete marker is published before any data files are
    changed. The final manifest is published only after all table writes
    succeed, so an interrupted rewrite cannot be mistaken for a legacy batch.
    """
    ensure_data_dir()

    failed_match_ids = failed_match_ids or []
    timeline_missing_match_ids = timeline_missing_match_ids or []
    timeline_error_match_ids = timeline_error_match_ids or []

    manifest_path = batch_manifest_path(lane, batch_id)
    started_at = datetime.now(timezone.utc).isoformat()
    _write_manifest_atomic(
        manifest_path,
        {
            "format_version": 1,
            "lane": lane,
            "batch_id": batch_id,
            "created_at": started_at,
            "status": "writing",
            "complete": False,
        },
    )

    row_counts = {
        "matches": write_parquet_batch(matches, "matches", batch_id, lane),
        "participants": write_parquet_batch(
            participants, "participants", batch_id, lane
        ),
        "snapshots": write_parquet_batch(
            snapshots, "snapshots", batch_id, lane
        ),
        "events": write_parquet_batch(events, "events", batch_id, lane),
    }

    all_matches_processed = (
        expected_match_count is None or len(matches) == expected_match_count
    )
    # Operational completion means every requested match produced its match
    # metadata and received a recorded timeline status. Timeline gaps are a
    # separate data-quality outcome; they should not force re-fetching every
    # successful match in the same batch on every subsequent run.
    complete = all_matches_processed and not failed_match_ids
    data_complete = (
        complete
        and not timeline_missing_match_ids
        and not timeline_error_match_ids
    )

    status = (
        "incomplete"
        if not complete
        else "complete" if data_complete else "complete_with_timeline_gaps"
    )

    manifest = {
        "format_version": 1,
        "lane": lane,
        "batch_id": batch_id,
        "created_at": started_at,
        "status": status,
        "expected_match_count": expected_match_count,
        "expected_match_ids": expected_match_ids,
        "processed_match_count": len(matches),
        "failed_match_ids": failed_match_ids,
        "timeline_missing_match_ids": timeline_missing_match_ids,
        "timeline_error_match_ids": timeline_error_match_ids,
        "row_counts": row_counts,
        "complete": complete,
        "data_complete": data_complete,
    }

    _write_manifest_atomic(manifest_path, manifest)

    logger.info(
        "[%s] Batch %s manifest written | complete=%s | counts=%s",
        lane,
        batch_id,
        complete,
        row_counts,
    )
    return manifest
