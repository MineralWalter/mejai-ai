
import logging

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


logger = logging.getLogger(__name__)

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

        logger.exception(
            "Timeline processing failed | region=%s | match_id=%s",
            routing_region,
            match_id,
        )

        if failed:
            logger.warning(
                "Timeline failure recorded | region=%s | match_id=%s",
                routing_region,
                match_id,
            )
            return "failed"

        logger.warning(
            "Could not record timeline failure | "
            "region=%s | match_id=%s | lease lost",
            routing_region,
            match_id,
        )
        return "lease_lost"

    if complete_timeline(match_id, lease_token):
        logger.info(
            "Timeline completed | region=%s | match_id=%s | "
            "snapshots=%s | events=%s | batch=%s",
            routing_region,
            match_id,
            len(snapshots),
            len(events),
            batch_id,
        )
        return "completed"

    logger.warning(
        "Timeline saved but job not completed | "
        "region=%s | match_id=%s | lease lost",
        routing_region,
        match_id,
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

    logger.info(
        "Timeline worker started | region=%s | max_jobs=%s",
        routing_region,
        max_jobs,
    )

    while claimed_count < max_jobs and not stop_event.is_set():

        job = claim_timeline(
            routing_region,
            lease_seconds=LEASE_SECONDS,
            max_attempts=MAX_ATTEMPTS,
        )

        if job is None:
            logger.info(
                "No eligible timeline jobs | region=%s",
                routing_region,
            )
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

    logger.info(
        "Timeline worker finished | region=%s | claimed=%s | "
        "saved=%s | completed=%s | failed=%s | lease_lost=%s",
        routing_region,
        claimed_count,
        saved_count,
        completed_count,
        failed_count,
        lease_lost_count,
    )

    return {
        "claimed": claimed_count,
        "saved": saved_count,
        "completed": completed_count,
        "failed": failed_count,
        "lease_lost": lease_lost_count,
    }
