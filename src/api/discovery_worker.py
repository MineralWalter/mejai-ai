
from src.api.riot_client import (
    get_match_ids,
    infer_routing,
    stop_event,
)

from src.database.postgres_client import get_connection

from src.database.queue import (
    claim_player_region,
    complete_player_region,
    fail_player_region,
)


VALID_REGIONS = {"sea", "asia", "europe", "americas"}

MAX_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 60


def register_match_ids(match_ids, routing_region):
    """
    Register discovered matches and create their processing records.

    Existing records are left unchanged, making this safe to retry.
    """

    if routing_region not in VALID_REGIONS:
        raise ValueError(f"Invalid routing region: {routing_region}")

    # Validate and remove duplicate match IDs.
    unique_ids = []
    seen = set()

    for match_id in match_ids:
        if (
            not isinstance(match_id, str)
            or not match_id
            or match_id.strip() != match_id
        ):
            raise ValueError(f"Invalid match ID: {match_id!r}")

        actual_region = infer_routing(match_id)

        if actual_region != routing_region:
            raise ValueError(
                f"Routing mismatch for {match_id}: "
                f"expected {routing_region}, got {actual_region}"
            )

        if match_id not in seen:
            unique_ids.append(match_id)
            seen.add(match_id)

    if not unique_ids:
        return 0

    match_rows = [
        (match_id, routing_region)
        for match_id in unique_ids
    ]

    processing_rows = [
        (match_id,)
        for match_id in unique_ids
    ]

    with get_connection() as connection:
        with connection.cursor() as cursor:

            # Register matches. Existing matches are not overwritten.
            cursor.executemany(
                """
                INSERT INTO matches (
                    match_id,
                    routing_region
                )
                VALUES (%s, %s)
                ON CONFLICT (match_id) DO NOTHING
                """,
                match_rows,
            )

            # Create processing jobs only when they don't already exist.
            cursor.executemany(
                """
                INSERT INTO match_processing (match_id)
                VALUES (%s)
                ON CONFLICT (match_id) DO NOTHING
                """,
                processing_rows,
            )

            # Confirm all matches exist and have the expected region.
            cursor.execute(
                """
                SELECT match_id, routing_region
                FROM matches
                WHERE match_id = ANY(%s)
                """,
                (unique_ids,),
            )

            stored_regions = dict(cursor.fetchall())

            if len(stored_regions) != len(unique_ids):
                raise RuntimeError(
                    "Not all discovered matches were registered"
                )

            for match_id, stored_region in stored_regions.items():
                if stored_region != routing_region:
                    raise RuntimeError(
                        f"Existing routing mismatch for {match_id}: "
                        f"database={stored_region}, "
                        f"discovered={routing_region}"
                    )

    return len(unique_ids)


def process_one_player_region(routing_region):
    """Claim and process one player-region job."""

    job = claim_player_region(routing_region)

    if job is None:
        return None

    puuid = job["puuid"]
    lease_token = job["lease_token"]

    try:
        match_ids = get_match_ids(puuid, routing_region)

        if match_ids is None:
            raise RuntimeError("Match-list request failed")

        registered = register_match_ids(match_ids, routing_region)

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

        failed = fail_player_region(
            puuid,
            routing_region,
            lease_token,
            error,
            max_attempts=MAX_ATTEMPTS,
            retry_delay_seconds=RETRY_DELAY_SECONDS,
        )

        if failed:
            print(
                f"[{routing_region}] Failed player {puuid[:8]}: {error}"
            )
        else:
            print(
                f"[{routing_region}] Could not record failure for "
                f"{puuid[:8]}: lease is no longer valid"
            )

        return "failed"

    completed = complete_player_region(
        puuid,
        routing_region,
        lease_token,
    )

    if not completed:
        print(
            f"[{routing_region}] Matches registered for {puuid[:8]}, "
            "but the player lease was no longer valid"
        )
        return "lease_lost"

    print(
        f"[{routing_region}] Completed {puuid[:8]} | "
        f"{registered} match IDs registered"
    )

    return "completed"


def run_region(routing_region, max_jobs=1):
    """
    Process up to max_jobs for one routing region.

    The default of one job is intentional for initial testing.
    """

    if routing_region not in VALID_REGIONS:
        raise ValueError(f"Invalid routing region: {routing_region}")

    if (
        isinstance(max_jobs, bool)
        or not isinstance(max_jobs, int)
        or max_jobs < 1
    ):
        raise ValueError("max_jobs must be a positive integer")

    processed = 0

    while processed < max_jobs and not stop_event.is_set():
        result = process_one_player_region(routing_region)

        if result is None:
            print(f"[{routing_region}] No eligible player jobs")
            break

        processed += 1

    return processed
