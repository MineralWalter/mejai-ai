
import os
import re

import pandas as pd


DATA_DIR = "data/parquet"

FOLDERS = ["matches", "participants", "snapshots", "events"]

VALID_LANES = {"americas", "asia", "europe", "sea"}


def ensure_data_dir():
    """Create Parquet output folders if missing."""

    for folder in FOLDERS:
        os.makedirs(os.path.join(DATA_DIR, folder), exist_ok=True)


def next_batch_id(lane, folders):
    """Find the next available batch number for a region."""

    if lane not in VALID_LANES:
        raise ValueError(f"Invalid lane: {lane}")

    batch_ids = []

    pattern = re.compile(
        rf"^{re.escape(lane)}_part_(\d+)\.parquet$"
    )

    for folder in folders:
        folder_path = os.path.join(DATA_DIR, folder)

        if not os.path.isdir(folder_path):
            continue

        for filename in os.listdir(folder_path):
            match = pattern.match(filename)

            if match:
                batch_ids.append(int(match.group(1)))

    return max(batch_ids, default=-1) + 1


def next_match_data_batch_id(lane):
    return next_batch_id(lane, ["matches", "participants"])


def next_timeline_batch_id(lane):
    return next_batch_id(lane, ["snapshots", "events"])


def _write_parquet_group(data_groups, batch_id, lane):
    """
    Write related datasets using one batch ID.

    Temporary files are written first, then moved into place.
    Existing output files are never overwritten.
    """

    ensure_data_dir()

    outputs = []

    for data, folder in data_groups:
        if not data:
            continue

        filepath = os.path.join(
            DATA_DIR,
            folder,
            f"{lane}_part_{batch_id:05d}.parquet",
        )

        temp_path = filepath + ".tmp"

        if os.path.exists(filepath) or os.path.exists(temp_path):
            raise FileExistsError(filepath)

        outputs.append((data, filepath, temp_path))

    committed = []

    try:
        # Prepare every dataset before publishing any of them.
        for data, filepath, temp_path in outputs:
            df = pd.DataFrame(data)
            df.to_parquet(temp_path, index=False)

        # Move completed temporary files into their final locations.
        for _, filepath, temp_path in outputs:
            if os.path.exists(filepath):
                raise FileExistsError(filepath)

            os.replace(temp_path, filepath)
            committed.append(filepath)

    except Exception:
        # Clean up temporary and partially published files.
        for _, _, temp_path in outputs:
            if os.path.exists(temp_path):
                os.remove(temp_path)

        for filepath in committed:
            if os.path.exists(filepath):
                os.remove(filepath)

        raise

    for data, filepath, _ in outputs:
        print(f"[{lane}] Saved {len(data)} rows -> {filepath}")


def write_parquet_batch(data, folder, batch_id, lane):
    """Write one dataset."""

    _write_parquet_group(
        [(data, folder)],
        batch_id,
        lane,
    )


def save_match_data_batch(matches, participants, batch_id, lane):
    """Save match metadata and participants together."""

    if bool(matches) != bool(participants):
        raise ValueError(
            "Match metadata and participant outputs must both be present"
        )

    _write_parquet_group(
        [
            (matches, "matches"),
            (participants, "participants"),
        ],
        batch_id,
        lane,
    )


def save_timeline_batch(snapshots, events, batch_id, lane):
    """Save timeline snapshots and events together."""

    _write_parquet_group(
        [
            (snapshots, "snapshots"),
            (events, "events"),
        ],
        batch_id,
        lane,
    )


def save_match_batch(
    matches,
    participants,
    snapshots,
    events,
    batch_id,
    lane,
):
    """
    Legacy combined writer retained for the existing main.py.
    """

    _write_parquet_group(
        [
            (matches, "matches"),
            (participants, "participants"),
            (snapshots, "snapshots"),
            (events, "events"),
        ],
        batch_id,
        lane,
    )
