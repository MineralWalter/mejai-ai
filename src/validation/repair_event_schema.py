
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.parquet_writer import EVENT_SCHEMA


EVENT_DIR = Path("data/parquet/events")
BACKUP_DIR = Path("data/parquet_schema_backups/events")

EXPECTED_ISSUES = {
    "sea_part_00291.parquet": {
        "missing": {
            "assisting_ids",
            "building_type",
            "killer_id",
            "lane_type",
            "monster_sub_type",
            "monster_type",
            "team_id",
            "victim_id",
        },
        "types": {
            "position_x": "null",
            "position_y": "null",
            "participant_id": "int64",
        },
    },
    "sea_part_00292.parquet": {
        "missing": {
            "building_type",
            "lane_type",
            "team_id",
        },
        "types": {},
    },
}


def validate_schema_difference(path, table, expected_issue):
    """Only repair the schema differences identified in our audit."""

    actual = table.schema

    missing = set(EVENT_SCHEMA.names) - set(actual.names)
    extra = set(actual.names) - set(EVENT_SCHEMA.names)

    mismatched = {
        name: str(actual.field(name).type)
        for name in EVENT_SCHEMA.names
        if name in actual.names
        and actual.field(name).type != EVENT_SCHEMA.field(name).type
    }

    if missing != expected_issue["missing"]:
        raise ValueError(
            f"Unexpected missing columns in {path.name}: {missing}"
        )

    if extra:
        raise ValueError(
            f"Unexpected extra columns in {path.name}: {extra}"
        )

    if mismatched != expected_issue["types"]:
        raise ValueError(
            f"Unexpected type differences in {path.name}: {mismatched}"
        )


def repair_file(filename, expected_issue):
    path = EVENT_DIR / filename
    backup_path = BACKUP_DIR / filename
    temp_path = path.with_name(path.name + ".tmp")

    if not path.exists():
        raise FileNotFoundError(path)

    if backup_path.exists():
        raise FileExistsError(
            f"Backup already exists: {backup_path}"
        )

    if temp_path.exists():
        raise FileExistsError(
            f"Temporary file already exists: {temp_path}"
        )

    original = pq.read_table(path)

    validate_schema_difference(
        path,
        original,
        expected_issue,
    )

    # Rebuild using the canonical event schema.
    normalized = pa.Table.from_pylist(
        original.to_pylist(),
        schema=EVENT_SCHEMA,
    )

    if normalized.num_rows != original.num_rows:
        raise RuntimeError("Row count changed during normalisation")

    # Write and verify the replacement before touching the original.
    pq.write_table(normalized, temp_path)

    check = pq.read_table(temp_path)

    if check.num_rows != original.num_rows:
        temp_path.unlink()
        raise RuntimeError("Temporary file row count verification failed")

    if check.schema.names != EVENT_SCHEMA.names:
        temp_path.unlink()
        raise RuntimeError("Temporary file column verification failed")

    for field in EVENT_SCHEMA:
        if check.schema.field(field.name).type != field.type:
            temp_path.unlink()
            raise RuntimeError(
                f"Temporary file has incorrect type for {field.name}"
            )

    # Keep a separate backup before replacing the original.
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backup_path)

    try:
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    print(
        f"REPAIRED {filename} | "
        f"Preserved rows: {check.num_rows:,} | "
        f"Backup: {backup_path}"
    )


def main():
    for filename, expected_issue in EXPECTED_ISSUES.items():
        repair_file(filename, expected_issue)

    print("\nEVENT SCHEMA REPAIR COMPLETED")


if __name__ == "__main__":
    main()
