
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


VALID_REGIONS = {"sea", "asia", "europe", "americas"}

EXPECTED_COLUMNS = {
    "matches": {
        "match_id",
        "game_id",
        "game_creation",
        "game_start_timestamp",
        "game_duration",
        "game_end_timestamp",
        "game_version",
        "queue_id",
        "map_id",
        "game_mode",
        "game_type",
        "platform_id",
        "end_of_game_result",
    },
    "participants": {
        "match_id",
        "participant_id",
        "puuid",
        "team_id",
        "team_position",
        "champion_id",
        "champion_name",
        "win",
        "gold_earned",
        "gold_spent",
        "champ_level",
        "champ_experience",
        "kills",
        "deaths",
        "assists",
        "damage_dealt_to_champions",
        "damage_taken",
        "item0",
        "item1",
        "item2",
        "item3",
        "item4",
        "item5",
        "item6",
    },
    "snapshots": {
        "match_id",
        "timestamp",
        "participant_id",
        "current_gold",
        "total_gold",
        "gold_per_second",
        "level",
        "xp",
        "minions_killed",
        "jungle_minions_killed",
        "position_x",
        "position_y",
    },
    "events": {
        "match_id",
        "timestamp",
        "event_type",
        "position_x",
        "position_y",
        "participant_id",
        "item_id",
        "before_item_id",
        "after_item_id",
        "killer_id",
        "victim_id",
        "assisting_ids",
        "monster_type",
        "monster_sub_type",
        "building_type",
        "lane_type",
        "team_id",
    },
}

ALLOWED_EVENT_TYPES = {
    "ITEM_PURCHASED",
    "ITEM_SOLD",
    "ITEM_UNDO",
    "CHAMPION_KILL",
    "BUILDING_KILL",
    "ELITE_MONSTER_KILL",
}


class ValidationReport:
    """Collect validation results for one batch."""

    def __init__(self, region, stage, batch_id):
        self.region = region
        self.stage = stage
        self.batch_id = batch_id
        self.checks = []

    def add(self, level, name, message):
        self.checks.append({
            "level": level,
            "check": name,
            "message": message,
        })

    @property
    def status(self):
        if any(check["level"] == "FAIL" for check in self.checks):
            return "FAIL"

        if any(check["level"] == "WARNING" for check in self.checks):
            return "WARNING"

        return "PASS"

    def to_dict(self):
        counts = Counter(
            check["level"] for check in self.checks
        )

        return {
            "region": self.region,
            "stage": self.stage,
            "batch_id": self.batch_id,
            "status": self.status,
            "summary": {
                "passed": counts["PASS"],
                "warnings": counts["WARNING"],
                "failed": counts["FAIL"],
            },
            "checks": self.checks,
        }


def _read_table(
    path,
    dataset,
    report,
    optional=False,
):
    """Read a Parquet file and check its expected columns."""

    if not path.exists():
        level = "WARNING" if optional else "FAIL"

        report.add(
            level,
            f"{dataset}_file",
            f"File not found: {path}",
        )
        return None

    try:
        table = pq.read_table(path)

    except Exception as exc:
        report.add(
            "FAIL",
            f"{dataset}_read",
            f"Could not read Parquet file: {exc}",
        )
        return None

    missing = EXPECTED_COLUMNS[dataset] - set(table.column_names)

    if missing:
        report.add(
            "FAIL",
            f"{dataset}_schema",
            f"Missing columns: {sorted(missing)}",
        )
        return None

    report.add(
        "PASS",
        f"{dataset}_schema",
        f"All {len(EXPECTED_COLUMNS[dataset])} expected columns are present.",
    )

    if table.num_rows == 0:
        level = "WARNING" if optional else "FAIL"

        report.add(
            level,
            f"{dataset}_rows",
            "Dataset contains zero rows.",
        )
    else:
        report.add(
            "PASS",
            f"{dataset}_rows",
            f"Read {table.num_rows:,} rows.",
        )

    return table


def _check_not_null(table, columns, dataset, report):
    """Check that key columns contain no null values."""

    for column in columns:
        null_count = table[column].null_count

        if null_count:
            report.add(
                "FAIL",
                f"{dataset}_{column}_nulls",
                f"{null_count:,} null values found in {column}.",
            )
        else:
            report.add(
                "PASS",
                f"{dataset}_{column}_nulls",
                f"No null values in {column}.",
            )


def _check_unique(
    table,
    columns,
    dataset,
    report,
    level="FAIL",
):
    """Check uniqueness of one or more key columns."""

    rows = table.select(columns).to_pylist()
    seen = set()
    duplicates = []

    for row in rows:
        key = tuple(row[column] for column in columns)

        if key in seen:
            duplicates.append(key)
        else:
            seen.add(key)

    if duplicates:
        report.add(
            level,
            f"{dataset}_duplicates",
            (
                f"{len(duplicates):,} duplicate keys found for "
                f"{columns}. Examples: {duplicates[:5]}"
            ),
        )
    else:
        report.add(
            "PASS",
            f"{dataset}_duplicates",
            f"No duplicate keys found for {columns}.",
        )


def _check_participant_coverage(
    participants,
    dataset,
    expected_participants,
    report,
):
    """Check participant counts for each match."""

    participant_ids_by_match = defaultdict(set)

    for row in participants.select(
        ["match_id", "participant_id"]
    ).to_pylist():
        participant_ids_by_match[row["match_id"]].add(
            row["participant_id"]
        )

    unusual = {
        match_id: len(ids)
        for match_id, ids in participant_ids_by_match.items()
        if len(ids) != expected_participants
    }

    if unusual:
        report.add(
            "WARNING",
            f"{dataset}_coverage",
            (
                f"{len(unusual):,} matches have a participant count "
                f"other than {expected_participants}. "
                f"Examples: {list(unusual.items())[:5]}"
            ),
        )
    else:
        report.add(
            "PASS",
            f"{dataset}_coverage",
            (
                f"Every match has {expected_participants} "
                "distinct participants."
            ),
        )

    return participant_ids_by_match


def validate_match_data_batch(
    region,
    batch_id,
    data_dir="data/parquet",
    expected_participants=10,
):
    """Validate one match metadata and participant batch."""

    report = ValidationReport(
        region,
        "match_data",
        batch_id,
    )

    base = Path(data_dir)

    matches_path = (
        base / "matches" / f"{region}_part_{batch_id:05d}.parquet"
    )

    participants_path = (
        base / "participants" / f"{region}_part_{batch_id:05d}.parquet"
    )

    matches = _read_table(
        matches_path, "matches", report
    )

    participants = _read_table(
        participants_path, "participants", report
    )

    if matches is None or participants is None:
        return report

    _check_not_null(
        matches,
        ["match_id"],
        "matches",
        report,
    )

    _check_not_null(
        participants,
        ["match_id", "participant_id", "puuid"],
        "participants",
        report,
    )

    _check_unique(
        matches,
        ["match_id"],
        "matches",
        report,
    )

    _check_unique(
        participants,
        ["match_id", "participant_id"],
        "participants",
        report,
    )

    match_ids = set(matches["match_id"].to_pylist())

    participant_rows = participants.select(
        ["match_id", "participant_id", "puuid"]
    ).to_pylist()

    participant_match_ids = {
        row["match_id"] for row in participant_rows
    }

    unknown_ids = participant_match_ids - match_ids
    missing_ids = match_ids - participant_match_ids

    if unknown_ids:
        report.add(
            "FAIL",
            "participant_match_references",
            (
                f"Participants reference {len(unknown_ids)} "
                f"unknown matches. Examples: {sorted(unknown_ids)[:5]}"
            ),
        )
    elif missing_ids:
        report.add(
            "FAIL",
            "participant_match_references",
            (
                f"{len(missing_ids)} matches have no participant "
                f"records. Examples: {sorted(missing_ids)[:5]}"
            ),
        )
    else:
        report.add(
            "PASS",
            "participant_match_references",
            "All participants reference a match in this batch.",
        )

    participant_ids_by_match = _check_participant_coverage(
        participants,
        "participants",
        expected_participants,
        report,
    )

    # Participant IDs should be unique within a match.
    duplicate_puuids = set()
    for row in participant_rows:
        key = (row["match_id"], row["puuid"])
        if key in duplicate_puuids:
            break
        duplicate_puuids.add(key)

    puuid_keys = [
        (row["match_id"], row["puuid"])
        for row in participant_rows
    ]

    if len(puuid_keys) != len(set(puuid_keys)):
        report.add(
            "WARNING",
            "participant_puuid_duplicates",
            "A PUUID appears more than once within a match.",
        )
    else:
        report.add(
            "PASS",
            "participant_puuid_duplicates",
            "No repeated PUUIDs within individual matches.",
        )

    return report


def validate_timeline_batch(
    region,
    batch_id,
    data_dir="data/parquet",
    expected_participants=10,
):
    """Validate one snapshot and event batch."""

    report = ValidationReport(
        region,
        "timeline",
        batch_id,
    )

    base = Path(data_dir)

    snapshots_path = (
        base / "snapshots" / f"{region}_part_{batch_id:05d}.parquet"
    )

    events_path = (
        base / "events" / f"{region}_part_{batch_id:05d}.parquet"
    )

    snapshots = _read_table(
        snapshots_path, "snapshots", report
    )

    if not events_path.exists():
        report.add(
            "WARNING",
            "event_data",
            "No events file exists. This may be valid when no event rows were extracted.",
        )
        return report

    events = _read_table(
        events_path,
        "events",
        report,
    )

    if events is None:
        return report

    if snapshots is None:
        return report

    _check_not_null(
        snapshots,
        ["match_id", "timestamp", "participant_id"],
        "snapshots",
        report,
    )

    _check_unique(
        snapshots,
        ["match_id", "timestamp", "participant_id"],
        "snapshots",
        report,
    )

    snapshot_rows = snapshots.select(
        ["match_id", "timestamp", "participant_id"]
    ).to_pylist()

    snapshot_match_ids = {
        row["match_id"] for row in snapshot_rows
    }

    participants_by_match = defaultdict(set)
    participants_by_frame = Counter()

    for row in snapshot_rows:
        match_id = row["match_id"]
        timestamp = row["timestamp"]
        participant_id = row["participant_id"]

        participants_by_match[match_id].add(participant_id)
        participants_by_frame[(match_id, timestamp)] += 1

    unusual_matches = {
        match_id: len(ids)
        for match_id, ids in participants_by_match.items()
        if len(ids) != expected_participants
    }

    if unusual_matches:
        report.add(
            "WARNING",
            "snapshot_participant_coverage",
            (
                f"{len(unusual_matches):,} matches do not have "
                f"{expected_participants} distinct participants. "
                f"Examples: {list(unusual_matches.items())[:5]}"
            ),
        )
    else:
        report.add(
            "PASS",
            "snapshot_participant_coverage",
            (
                f"All matches have {expected_participants} "
                "distinct participants in their snapshots."
            ),
        )

    unusual_frames = {
        key: count
        for key, count in participants_by_frame.items()
        if count != expected_participants
    }

    if unusual_frames:
        report.add(
            "WARNING",
            "snapshot_frame_coverage",
            (
                f"{len(unusual_frames):,} match frames do not have "
                f"{expected_participants} snapshots. "
                f"Examples: {list(unusual_frames.items())[:5]}"
            ),
        )
    else:
        report.add(
            "PASS",
            "snapshot_frame_coverage",
            (
                f"Every frame contains {expected_participants} "
                "participant snapshots."
            ),
        )

    if events is None:
        report.add(
            "WARNING",
            "event_data",
            (
                "No events file was found. This may be valid when "
                "the writer has no event rows to save."
            ),
        )
        return report

    if events.num_rows == 0:
        report.add(
            "WARNING",
            "event_data",
            "Event file exists but contains zero rows.",
        )
        return report

    _check_not_null(
        events,
        ["match_id", "timestamp", "event_type"],
        "events",
        report,
    )

    event_types = set(events["event_type"].to_pylist())
    invalid_types = event_types - ALLOWED_EVENT_TYPES

    if invalid_types:
        report.add(
            "FAIL",
            "event_types",
            f"Unexpected event types: {sorted(invalid_types)}",
        )
    else:
        report.add(
            "PASS",
            "event_types",
            "All event types are recognised.",
        )

    event_match_ids = set(events["match_id"].to_pylist())
    unknown_event_matches = event_match_ids - snapshot_match_ids

    if unknown_event_matches:
        report.add(
            "FAIL",
            "event_match_references",
            (
                f"Events reference {len(unknown_event_matches)} "
                "matches without snapshots. "
                f"Examples: {sorted(unknown_event_matches)[:5]}"
            ),
        )
    else:
        report.add(
            "PASS",
            "event_match_references",
            "All event match IDs have corresponding snapshot data.",
        )

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Validate selected LoL Parquet batches."
    )

    parser.add_argument(
        "--region",
        required=True,
        choices=sorted(VALID_REGIONS),
    )

    parser.add_argument(
        "--match-data-batch",
        type=int,
        help="Batch number for matches and participants.",
    )

    parser.add_argument(
        "--timeline-batch",
        type=int,
        help="Batch number for snapshots and events.",
    )

    parser.add_argument(
        "--data-dir",
        default="data/parquet",
        help="Parquet directory (default: data/parquet).",
    )

    parser.add_argument(
        "--expected-participants",
        type=int,
        default=10,
        help="Expected participants per match/frame (default: 10).",
    )

    args = parser.parse_args()

    if args.match_data_batch is None and args.timeline_batch is None:
        parser.error(
            "Specify --match-data-batch, --timeline-batch, or both."
        )

    if (
        (args.match_data_batch is not None and args.match_data_batch < 0)
        or (args.timeline_batch is not None and args.timeline_batch < 0)
    ):
        parser.error("Batch numbers cannot be negative.")

    if args.expected_participants < 1:
        parser.error("--expected-participants must be positive.")

    reports = []

    if args.match_data_batch is not None:
        reports.append(
            validate_match_data_batch(
                args.region,
                args.match_data_batch,
                args.data_dir,
                args.expected_participants,
            )
        )

    if args.timeline_batch is not None:
        reports.append(
            validate_timeline_batch(
                args.region,
                args.timeline_batch,
                args.data_dir,
                args.expected_participants,
            )
        )

    output = {
        "region": args.region,
        "reports": [report.to_dict() for report in reports],
        "overall_status": (
            "FAIL"
            if any(report.status == "FAIL" for report in reports)
            else (
                "WARNING"
                if any(report.status == "WARNING" for report in reports)
                else "PASS"
            )
        ),
    }

    print(json.dumps(output, indent=2))

    return 1 if output["overall_status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
