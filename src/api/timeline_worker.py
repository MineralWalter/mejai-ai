
from src.api.riot_client import infer_routing, stop_event
from src.process_match import process_timeline

from src.database.match_queue import (
    claim_timeline,
    complete_timeline,
    fail_timeline,
)

from src.parquet_writer import (
    next_timeline_batch_id,
    save_timeline_batch,
)


VALID_REGIONS = {"sea", "asia", "europe", "americas"}

MAX_JOBS = 1
LEASE_SECONDS = 900
MAX_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 60


def process_claimed_job(job, routing_region):
    """Fetch, save and complete one timeline job."""

    match_id = job["match_id"]
    lease_token = job["lease_token"]

    try:
        if infer_routing(match_id) != routing_region:
            raise ValueError(f"Match routing mismatch: {match_id}")

        result = process_timeline(match_id)

        if result is None:
            raise RuntimeError("Timeline extraction failed")

        snapshots = result.get("snapshots")
        events = result.get("events")

        if not isinstance(snapshots, list) or not isinstance(events, list):
            raise ValueError("Invalid timeline extraction output")

        if not snapshots and not events:
            raise ValueError("Timeline returned no snapshot or event rows")

        batch_id = next_timeline_batch_id(routing_region)

        save_timeline_batch(
            snapshots=snapshots,
            events=events,
            batch_id=batch_id,
            lane=routing_region,
            check_existing=job["attempt_count"] > 1,
        )

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

        failed = fail_timeline(
            match_id,
            lease_token,
            error,
            max_attempts=MAX_ATTEMPTS,
            retry_delay_seconds=RETRY_DELAY_SECONDS,
        )

        if failed:
            print(f"[{routing_region}] Failed {match_id}: {error}")
            return "failed"

        print(
            f"[{routing_region}] Could not record failure for "
            f"{match_id}: lease is no longer valid"
        )
        return "lease_lost"

    if complete_timeline(match_id, lease_token):
        print(
            f"[{routing_region}] Timeline completed {match_id} | "
            f"Snapshots: {len(snapshots)} | "
            f"Events: {len(events)} | "
            f"Batch: {batch_id}"
        )
        return "completed"

    print(
        f"[{routing_region}] Timeline saved for {match_id}, "
        "but the job could not be completed: lease is no longer valid"
    )
    return "saved_lease_lost"


def run_region(routing_region, max_jobs=MAX_JOBS):
    """Process up to max_jobs timeline records for one region."""

    if routing_region not in VALID_REGIONS:
        raise ValueError(f"Invalid routing region: {routing_region}")

    if (
        isinstance(max_jobs, bool)
        or not isinstance(max_jobs, int)
        or max_jobs < 1
    ):
        raise ValueError("max_jobs must be a positive integer")

    claimed_count = 0
    saved_count = 0
    completed_count = 0
    failed_count = 0
    lease_lost_count = 0

    print(f"[{routing_region}] Starting timeline worker")

    while claimed_count < max_jobs and not stop_event.is_set():

        job = claim_timeline(
            routing_region,
            lease_seconds=LEASE_SECONDS,
            max_attempts=MAX_ATTEMPTS,
        )

        if job is None:
            print(f"[{routing_region}] No eligible timeline jobs")
            break

        claimed_count += 1

        status = process_claimed_job(job, routing_region)

        if status == "completed":
            saved_count += 1
            completed_count += 1

        elif status == "saved_lease_lost":
            saved_count += 1
            lease_lost_count += 1

        elif status == "failed":
            failed_count += 1

        else:
            lease_lost_count += 1

    print(
        f"[{routing_region}] Timeline worker finished | "
        f"Claimed: {claimed_count} | "
        f"Saved: {saved_count} | "
        f"Completed: {completed_count} | "
        f"Failed: {failed_count}"
    )

    return {
        "claimed": claimed_count,
        "saved": saved_count,
        "completed": completed_count,
        "failed": failed_count,
        "lease_lost": lease_lost_count,
    }
