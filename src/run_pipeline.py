import logging
import argparse
import json
import re
from pathlib import Path
from src.logging_config import configure_logging
from src.database.pipeline_status import get_pipeline_status

from src.api.riot_client import stop_event

from src.api.discovery_worker import run_region as run_discovery

from src.api.match_data_worker import run_region as run_match_data

from src.api.timeline_worker import run_region as run_timeline

from src.parquet_writer import (
    DATA_DIR,
    next_match_data_batch_id,
    next_timeline_batch_id,
)

from src.validation.parquet_validator import (
    validate_match_data_batch,
    validate_timeline_batch,
)


VALID_REGIONS = ["sea", "asia", "europe", "americas"]
logger = logging.getLogger(__name__)

def nonnegative_int(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Must be an integer"
        ) from exc

    if number < 0:
        raise argparse.ArgumentTypeError(
            "Must be zero or greater"
        )

    return number


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the LoL match data collection pipeline"
    )

    parser.add_argument(
        "--region",
        required=True,
        choices=VALID_REGIONS,
        help="Riot routing region",
    )

    parser.add_argument(
        "--discover",
        type=nonnegative_int,
        default=0,
        metavar="N",
        help="Number of player-region jobs to process",
    )

    parser.add_argument(
        "--match-data",
        type=nonnegative_int,
        default=0,
        metavar="N",
        help="Number of match-data jobs to process",
    )

    parser.add_argument(
        "--timeline",
        type=nonnegative_int,
        default=0,
        metavar="N",
        help="Number of timeline jobs to process",
    )

    parser.add_argument(
        "--status",
        action="store_true",
        help="Display PostgreSQL queue status",
    )

    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate the latest available batches",
    )

    parser.add_argument(
        "--validate-batch",
        type=nonnegative_int,
        metavar="N",
        help="Validate one batch number across available stages",
    )

    parser.add_argument(
        "--validate-from",
        type=nonnegative_int,
        metavar="N",
        help="First batch number to validate (inclusive)",
    )

    parser.add_argument(
        "--validate-to",
        type=nonnegative_int,
        metavar="N",
        help="Last batch number to validate (inclusive)",
    )

    args = parser.parse_args()

    # Validate the selected validation mode.
    has_range_start = args.validate_from is not None
    has_range_end = args.validate_to is not None

    if has_range_start != has_range_end:
        parser.error(
            "--validate-from and --validate-to must be used together"
        )

    if args.validate and (
        args.validate_batch is not None or has_range_start
    ):
        parser.error(
            "--validate cannot be combined with an explicit batch selection"
        )

    if args.validate_batch is not None and has_range_start:
        parser.error(
            "--validate-batch cannot be combined with a batch range"
        )

    if (
        has_range_start
        and args.validate_from > args.validate_to
    ):
        parser.error(
            "--validate-from cannot be greater than --validate-to"
        )

    validation_requested = any([
        args.validate,
        args.validate_batch is not None,
        has_range_start,
    ])

    if not any([
        args.discover,
        args.match_data,
        args.timeline,
        args.status,
        validation_requested,
    ]):
        parser.error(
            "Select a processing stage, --status, or a validation option"
        )

    return args


def discover_batch_ids(region, folders):
    """Find existing batch IDs in the selected dataset folders."""

    pattern = re.compile(
        rf"^{re.escape(region)}_part_(\d+)\.parquet$"
    )

    batch_ids = set()

    for folder in folders:
        folder_path = Path(DATA_DIR) / folder

        if not folder_path.is_dir():
            continue

        for path in folder_path.iterdir():
            match = pattern.match(path.name)

            if match:
                batch_ids.add(int(match.group(1)))

    return sorted(batch_ids)


def select_batches(region, stage, mode, batch_number=None,
                   batch_from=None, batch_to=None):
    """Select available batch IDs independently for each stage."""

    if stage == "match_data":
        folders = ["matches", "participants"]
        latest_id = next_match_data_batch_id(region) - 1

    elif stage == "timeline":
        folders = ["snapshots", "events"]
        latest_id = next_timeline_batch_id(region) - 1

    else:
        raise ValueError(f"Unknown validation stage: {stage}")

    available = discover_batch_ids(region, folders)

    if mode == "latest":
        return [latest_id] if latest_id >= 0 else []

    if mode == "single":
        return (
            [batch_number]
            if batch_number in available
            else []
        )

    if mode == "range":
        return [
            batch_id
            for batch_id in available
            if batch_from <= batch_id <= batch_to
        ]

    raise ValueError(f"Unknown selection mode: {mode}")


def validate_batches(
    region,
    mode,
    batch_number=None,
    batch_from=None,
    batch_to=None,
):
    """Validate selected batches for match data and timeline."""

    selected = {
        "match_data": select_batches(
            region,
            "match_data",
            mode,
            batch_number,
            batch_from,
            batch_to,
        ),
        "timeline": select_batches(
            region,
            "timeline",
            mode,
            batch_number,
            batch_from,
            batch_to,
        ),
    }

    reports = []

    for batch_id in selected["match_data"]:
        print(f"\nValidating match-data batch: {batch_id}")

        reports.append(
            validate_match_data_batch(region, batch_id)
        )

    for batch_id in selected["timeline"]:
        print(f"\nValidating timeline batch: {batch_id}")

        reports.append(
            validate_timeline_batch(region, batch_id)
        )

    if mode == "single" and not reports:
        overall_status = "FAIL"
        message = f"No batch files found for batch {batch_number}."

    elif not reports:
        overall_status = "WARNING"
        message = "No batches found in the selected range."

    elif any(report.status == "FAIL" for report in reports):
        overall_status = "FAIL"
        message = None

    elif any(report.status == "WARNING" for report in reports):
        overall_status = "WARNING"
        message = None

    else:
        overall_status = "PASS"
        message = None

    output = {
        "region": region,
        "selection": {
            "mode": mode,
            "match_data_batches": selected["match_data"],
            "timeline_batches": selected["timeline"],
        },
        "overall_status": overall_status,
        "reports": [
            report.to_dict()
            for report in reports
        ],
    }

    if message:
        output["message"] = message

    print("\n" + "=" * 55)
    print("DATA VALIDATION SUMMARY")
    print("=" * 55)

    print(json.dumps(output, indent=2))

    return overall_status != "FAIL"


def main():
    args = parse_args()
    configure_logging()
    region = args.region
    logger.info(
        "Pipeline command started | region=%s",
        region,
    )
    has_work = any([
        args.discover,
        args.match_data,
        args.timeline,
    ])

    # Determine validation selection.
    if args.validate_batch is not None:
        validation_mode = "single"

    elif args.validate_from is not None:
        validation_mode = "range"

    else:
        validation_mode = "latest"

    # Status and validation can run independently.
    if not has_work:

        if args.status:
            print(json.dumps(
                get_pipeline_status(region),
                indent=2,
            ))

        if (
            args.validate
            or args.validate_batch is not None
            or args.validate_from is not None
        ):
            valid = validate_batches(
                region,
                validation_mode,
                args.validate_batch,
                args.validate_from,
                args.validate_to,
            )

            if not valid:
                return 1

        return 0

    results = {}

    print("=" * 55)
    print(f"LoL Data Collection Pipeline | Region: {region}")
    print("=" * 55)

    # Stage 1: Player discovery
    if args.discover:
        print("\n[1/3] PLAYER DISCOVERY")

        results["discovery"] = run_discovery(
            region,
            max_jobs=args.discover,
        )

    if stop_event.is_set():
        print("\nPipeline stopped: Riot API request halted.")
        return 1

    # Stage 2: Match metadata and participants
    if args.match_data:
        print("\n[2/3] MATCH DATA")

        results["match_data"] = run_match_data(
            region,
            batch_size=args.match_data,
        )

    if stop_event.is_set():
        print("\nPipeline stopped: Riot API request halted.")
        return 1

    # Stage 3: Timeline
    if args.timeline:
        print("\n[3/3] TIMELINE")

        results["timeline"] = run_timeline(
            region,
            max_jobs=args.timeline,
        )

    print("\n" + "=" * 55)
    print("PIPELINE SUMMARY")
    print("=" * 55)

    print(json.dumps(results, indent=2, default=str))

    if args.status:
        print("\nQUEUE STATUS AFTER PROCESSING")

        print(json.dumps(
            get_pipeline_status(region),
            indent=2,
        ))

    if (
        args.validate
        or args.validate_batch is not None
        or args.validate_from is not None
    ):
        valid = validate_batches(
            region,
            validation_mode,
            args.validate_batch,
            args.validate_from,
            args.validate_to,
        )

        if not valid:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
