import pyarrow as pa
import pyarrow.parquet as pq
import os
import re
import pandas as pd


DATA_DIR = "data/parquet"

FOLDERS = ["matches", "participants", "snapshots", "events"]

VALID_LANES = {"americas", "asia", "europe", "sea"}
EVENT_SCHEMA = pa.schema([
    ("match_id", pa.string()),
    ("timestamp", pa.int64()),
    ("event_type", pa.string()),
    ("position_x", pa.float64()),
    ("position_y", pa.float64()),
    ("participant_id", pa.float64()),
    ("item_id", pa.float64()),
    ("before_item_id", pa.float64()),
    ("after_item_id", pa.float64()),
    ("killer_id", pa.float64()),
    ("victim_id", pa.float64()),
    ("assisting_ids", pa.list_(pa.int64())),
    ("monster_type", pa.string()),
    ("monster_sub_type", pa.string()),
    ("building_type", pa.string()),
    ("lane_type", pa.string()),
    ("team_id", pa.float64()),
])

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

def _existing_match_ids(folder, lane, requested_ids):
    """Find which requested match IDs already exist in a Parquet dataset."""

    requested_ids = set(requested_ids)

    if not requested_ids:
        return set()

    folder_path = os.path.join(DATA_DIR, folder)

    if not os.path.isdir(folder_path):
        return set()

    pattern = re.compile(
        rf"^{re.escape(lane)}_part_(\d+)\.parquet$"
    )

    found = set()

    for filename in sorted(os.listdir(folder_path)):
        if not pattern.match(filename):
            continue

        filepath = os.path.join(folder_path, filename)

        table = pq.read_table(filepath, columns=["match_id"])

        found.update(
            match_id
            for match_id in table["match_id"].to_pylist()
            if match_id in requested_ids
        )

        if found == requested_ids:
            break

    return found


def _rows_not_already_saved(rows, existing_ids):
    return [
        row for row in rows
        if row["match_id"] not in existing_ids
    ]


def _write_parquet_group(data_groups, batch_id, lane):
    """
    Write related datasets using one batch ID.

    Event data uses a fixed schema so optional event-specific
    fields remain consistent across Parquet batches.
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

        outputs.append((data, folder, filepath, temp_path))

    committed = []

    try:
        # Write all temporary datasets first.
        for data, folder, filepath, temp_path in outputs:

            if folder == "events":
                table = pa.Table.from_pylist(
                    data,
                    schema=EVENT_SCHEMA,
                )
                pq.write_table(table, temp_path)

            else:
                df = pd.DataFrame(data)
                df.to_parquet(temp_path, index=False)

        # Publish completed temporary files.
        for _, _, filepath, temp_path in outputs:
            if os.path.exists(filepath):
                raise FileExistsError(filepath)

            os.replace(temp_path, filepath)
            committed.append(filepath)

    except Exception:
        for _, _, _, temp_path in outputs:
            if os.path.exists(temp_path):
                os.remove(temp_path)

        for filepath in committed:
            if os.path.exists(filepath):
                os.remove(filepath)

        raise

    for data, _, filepath, _ in outputs:
        print(f"[{lane}] Saved {len(data)} rows -> {filepath}")


def write_parquet_batch(data, folder, batch_id, lane):
    """Write one dataset."""

    _write_parquet_group(
        [(data, folder)],
        batch_id,
        lane,
    )

def save_match_data_batch(
    matches,
    participants,
    batch_id,
    lane,
    check_existing=False,
):
    """Save match metadata and participants without duplicating retries."""

    if not matches or not participants:
        raise ValueError(
            "Match metadata and participants must both be present"
        )

    match_ids = {row["match_id"] for row in matches}
    participant_match_ids = {
        row["match_id"] for row in participants
    }

    if match_ids != participant_match_ids:
        raise ValueError(
            "Match and participant outputs contain different match IDs"
        )

    existing_matches = set()
    existing_participants = set()

    if check_existing:
        existing_matches = _existing_match_ids(
            "matches", lane, match_ids
        )
        existing_participants = _existing_match_ids(
            "participants", lane, match_ids
        )

    matches_to_write = _rows_not_already_saved(
        matches, existing_matches
    )
    participants_to_write = _rows_not_already_saved(
        participants, existing_participants
    )

    if not matches_to_write and not participants_to_write:
        print(
            f"[{lane}] Match data already exists; "
            "skipping duplicate output"
        )

    else:
        _write_parquet_group(
            [
                (matches_to_write, "matches"),
                (participants_to_write, "participants"),
            ],
            batch_id,
            lane,
        )

    return {
        "matches_written": len(matches_to_write),
        "participants_written": len(participants_to_write),
    }   

def save_timeline_batch(
    snapshots,
    events,
    batch_id,
    lane,
    check_existing=False,
):
    """Save timeline data while avoiding duplicate retry output."""

    if not snapshots:
        raise ValueError("Timeline snapshots must be present")

    snapshot_ids = {row["match_id"] for row in snapshots}
    event_ids = {row["match_id"] for row in events}

    if not event_ids.issubset(snapshot_ids):
        raise ValueError(
            "Timeline snapshots and events contain different match IDs"
        )

    existing_snapshots = set()
    existing_events = set()

    if check_existing:
        existing_snapshots = _existing_match_ids(
            "snapshots", lane, snapshot_ids
        )
        existing_events = _existing_match_ids(
            "events", lane, event_ids
        )

    snapshots_to_write = _rows_not_already_saved(
        snapshots, existing_snapshots
    )
    events_to_write = _rows_not_already_saved(
        events, existing_events
    )

    if not snapshots_to_write and not events_to_write:
        print(
            f"[{lane}] Timeline data already exists; "
            "skipping duplicate output"
        )

    else:
        _write_parquet_group(
            [
                (snapshots_to_write, "snapshots"),
                (events_to_write, "events"),
            ],
            batch_id,
            lane,
        )

    return {
        "snapshots_written": len(snapshots_to_write),   
        "events_written": len(events_to_write),
    }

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
