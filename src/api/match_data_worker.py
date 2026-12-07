
import logging

from src.api.riot_client import infer_routing, stop_event
from src.process_match import process_match_data

from src.database.postgres_client import get_connection
from src.database.match_queue import (
    claim_match_data,
    complete_match_data,
    fail_match_data,
)

from src.parquet_writer import (
    next_match_data_batch_id,
    save_match_data_batch,
)


logger = logging.getLogger(__name__)

VALID_REGIONS = {"sea", "asia", "europe", "americas"}

BATCH_SIZE = 100
LEASE_SECONDS = 900
MAX_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 60


def register_discovered_players(participants, routing_region):
    """Register participant identities and their regional crawl jobs."""

    if routing_region not in VALID_REGIONS:
        raise ValueError(f"Invalid routing region: {routing_region}")

    puuids = set()

    for participant in participants:
        puuid = participant.get("puuid")

        if not isinstance(puuid, str) or not puuid.strip():
            raise ValueError("Invalid participant PUUID")

        puuids.add(puuid.strip())

    if not puuids:
        raise ValueError("No participant PUUIDs found")

    player_rows = [(puuid,) for puuid in sorted(puuids)]

    region_rows = [
        (puuid, routing_region)
        for puuid in sorted(puuids)
    ]

    with get_connection() as connection:
        with connection.cursor() as cursor:

            cursor.executemany(
                """
                INSERT INTO players (puuid)
                VALUES (%s)
                ON CONFLICT (puuid) DO NOTHING
                """,
                player_rows,
            )

            cursor.executemany(
                """
                INSERT INTO player_regions (
                    puuid,
                    routing_region
                )
                VALUES (%s, %s)
                ON CONFLICT (puuid, routing_region)
                DO UPDATE SET
                    crawl_status = 'pending',
                    next_attempt_at = CURRENT_TIMESTAMP,
                    last_error = NULL
                WHERE player_regions.crawl_status = 'legacy_unknown'
                """,
                region_rows,
            )

    return len(puuids)


def fail_job(job, error):
    """Return a claimed job to pending or mark it failed."""

    return fail_match_data(
        job["match_id"],
        job["lease_token"],
        error,
        max_attempts=MAX_ATTEMPTS,
        retry_delay_seconds=RETRY_DELAY_SECONDS,
    )


def run_region(routing_region, batch_size=BATCH_SIZE):
    """Process one batch of match metadata for a routing region."""

    if routing_region not in VALID_REGIONS:
        raise ValueError(f"Invalid routing region: {routing_region}")

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size must be a positive integer")

    logger.info(
        "Match-data worker started | region=%s | batch_size=%s",
        routing_region,
        batch_size,
    )

    successful = []
    claimed_count = 0
    failed_count = 0

    # Claim and fetch matches one at a time.
    while claimed_count < batch_size and not stop_event.is_set():

        job = claim_match_data(
            routing_region,
            lease_seconds=LEASE_SECONDS,
            max_attempts=MAX_ATTEMPTS,
        )

        if job is None:
            break

        claimed_count += 1
        match_id = job["match_id"]

        try:
            if infer_routing(match_id) != routing_region:
                raise ValueError(
                    f"Match routing mismatch: {match_id}"
                )

            result = process_match_data(match_id)

            if result is None:
                raise RuntimeError("Match-data extraction failed")

            successful.append((job, result))

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

            if fail_job(job, error):
                failed_count += 1

                logger.warning(
                    "Match-data job failed | region=%s | "
                    "match_id=%s | error=%s",
                    routing_region,
                    match_id,
                    error,
                )
            else:
                logger.warning(
                    "Could not record match-data failure | "
                    "region=%s | match_id=%s | lease lost",
                    routing_region,
                    match_id,
                )

            if stop_event.is_set():
                break

    if not successful:
        logger.info(
            "No successful match-data jobs | region=%s | "
            "claimed=%s | failed=%s",
            routing_region,
            claimed_count,
            failed_count,
        )

        return {
            "claimed": claimed_count,
            "saved": 0,
            "failed": failed_count,
        }

    matches = [result["match"] for _, result in successful]

    participants = [
        participant
        for _, result in successful
        for participant in result["participants"]
    ]

    try:
        # Discover new players from the extracted match participants.
        player_count = register_discovered_players(
            participants,
            routing_region,
        )

        # Allocate the next unused Parquet batch.
        batch_id = next_match_data_batch_id(routing_region)

        check_existing = any(
            job["attempt_count"] > 1
            for job, _ in successful
        )

        save_match_data_batch(
            matches=matches,
            participants=participants,
            batch_id=batch_id,
            lane=routing_region,
            check_existing=check_existing,
        )

    except Exception as exc:
        error = f"Batch output failed: {type(exc).__name__}: {exc}"

        logger.exception(
            "Match-data batch output failed | region=%s",
            routing_region,
        )

        for job, _ in successful:
            if fail_job(job, error):
                failed_count += 1
            else:
                logger.warning(
                    "Could not record batch failure | "
                    "region=%s | match_id=%s | lease lost",
                    routing_region,
                    job["match_id"],
                )

        return {
            "claimed": claimed_count,
            "saved": 0,
            "failed": failed_count,
        }

    # Only complete jobs after the Parquet output has been saved.
    completed_count = 0

    for job, _ in successful:
        if complete_match_data(
            job["match_id"],
            job["lease_token"],
        ):
            completed_count += 1
        else:
            logger.warning(
                "Could not complete match-data job | "
                "region=%s | match_id=%s | lease lost",
                routing_region,
                job["match_id"],
            )

    logger.info(
        "Match-data batch finished | region=%s | batch=%s | "
        "matches=%s | participants=%s | unique_players=%s | "
        "jobs_completed=%s | jobs_failed=%s",
        routing_region,
        batch_id,
        len(matches),
        len(participants),
        player_count,
        completed_count,
        failed_count,
    )

    return {
        "claimed": claimed_count,
        "saved": len(matches),
        "failed": failed_count,
    }
