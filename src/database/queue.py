
from uuid import UUID
from typing import Any

from psycopg.rows import dict_row

from src.database.postgres_client import get_connection


VALID_REGIONS = {"sea", "asia", "europe", "americas"}

DEFAULT_LEASE_SECONDS = 300
DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_RETRY_DELAY_SECONDS = 60


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_nonnegative_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_identity(puuid: str, routing_region: str) -> None:
    if not isinstance(puuid, str) or not puuid.strip():
        raise ValueError("puuid must be a non-empty string")

    if routing_region not in VALID_REGIONS:
        raise ValueError(f"Invalid routing region: {routing_region}")


def _normalise_token(token: UUID | str) -> UUID:
    try:
        return token if isinstance(token, UUID) else UUID(str(token))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid lease token") from exc


def claim_player_region(
    routing_region: str,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> dict[str, Any] | None:
    """
    Claim one pending or expired player-region job.

    Returns the claimed record, including its new lease token.
    Returns None when no eligible job is available.

    Expired jobs are reclaimed with a new token.
    Jobs that exhausted their attempts are marked failed.
    """

    if routing_region not in VALID_REGIONS:
        raise ValueError(f"Invalid routing region: {routing_region}")

    _validate_positive_integer(lease_seconds, "lease_seconds")
    _validate_positive_integer(max_attempts, "max_attempts")

    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:

            # An expired job that has exhausted its attempts
            # should no longer remain in progress.
            cursor.execute(
                """
                UPDATE player_regions
                SET
                    crawl_status = 'failed',
                    lease_token = NULL,
                    lease_expires_at = NULL,
                    last_error = COALESCE(
                        last_error,
                        'Lease expired after maximum attempts'
                    )
                WHERE
                    (
                        crawl_status = 'pending'
                        AND attempt_count >= %s
                    )
                    OR
                    (
                        crawl_status = 'in_progress'
                        AND lease_expires_at <= CURRENT_TIMESTAMP
                        AND attempt_count >= %s
                    )
                """,
                (max_attempts, max_attempts),
            )

            # Select one eligible job without blocking other workers.
            cursor.execute(
                """
                WITH candidate AS (
                    SELECT puuid, routing_region
                    FROM player_regions
                    WHERE routing_region = %s
                      AND attempt_count < %s
                      AND (
                          (
                              crawl_status = 'pending'
                              AND next_attempt_at <= CURRENT_TIMESTAMP
                          )
                          OR
                          (
                              crawl_status = 'in_progress'
                              AND lease_expires_at <= CURRENT_TIMESTAMP
                          )
                      )
                    ORDER BY
                        CASE
                            WHEN crawl_status = 'pending'
                                THEN next_attempt_at
                            ELSE lease_expires_at
                        END,
                        discovered_at,
                        puuid
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                UPDATE player_regions AS pr
                SET
                    crawl_status = 'in_progress',
                    attempt_count = pr.attempt_count + 1,
                    last_attempt_at = CURRENT_TIMESTAMP,
                    lease_token = gen_random_uuid(),
                    lease_expires_at =
                        CURRENT_TIMESTAMP + (%s * INTERVAL '1 second'),
                    last_error = NULL
                FROM candidate AS c
                WHERE pr.puuid = c.puuid
                  AND pr.routing_region = c.routing_region
                RETURNING
                    pr.puuid,
                    pr.routing_region,
                    pr.crawl_status,
                    pr.attempt_count,
                    pr.lease_token,
                    pr.lease_expires_at
                """,
                (routing_region, max_attempts, lease_seconds),
            )

            return cursor.fetchone()


def complete_player_region(
    puuid: str,
    routing_region: str,
    lease_token: UUID | str,
) -> bool:
    """
    Complete a player-region job using its active lease token.

    Returns False if the job was reclaimed, its lease expired,
    or the supplied token is incorrect.
    """

    _validate_identity(puuid, routing_region)
    token = _normalise_token(lease_token)

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE player_regions
                SET
                    crawl_status = 'completed',
                    completed_at = CURRENT_TIMESTAMP,
                    lease_token = NULL,
                    lease_expires_at = NULL,
                    last_error = NULL
                WHERE puuid = %s
                  AND routing_region = %s
                  AND crawl_status = 'in_progress'
                  AND lease_token = %s
                  AND lease_expires_at > CURRENT_TIMESTAMP
                """,
                (puuid, routing_region, token),
            )

            return cursor.rowcount == 1


def fail_player_region(
    puuid: str,
    routing_region: str,
    lease_token: UUID | str,
    error: str,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay_seconds: int = DEFAULT_RETRY_DELAY_SECONDS,
) -> bool:
    """
    Record a failed attempt.

    Returns the job to pending when attempts remain.
    Marks it failed when the maximum attempt count is reached.

    Returns False if the lease is no longer valid.
    """

    _validate_identity(puuid, routing_region)
    token = _normalise_token(lease_token)

    _validate_positive_integer(max_attempts, "max_attempts")
    _validate_nonnegative_integer(
        retry_delay_seconds,
        "retry_delay_seconds",
    )

    if not isinstance(error, str) or not error.strip():
        raise ValueError("error must be a non-empty string")

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE player_regions
                SET
                    crawl_status = CASE
                        WHEN attempt_count >= %s THEN 'failed'
                        ELSE 'pending'
                    END,

                    next_attempt_at = CASE
                        WHEN attempt_count >= %s THEN next_attempt_at
                        ELSE CURRENT_TIMESTAMP
                             + (%s * INTERVAL '1 second')
                    END,

                    lease_token = NULL,
                    lease_expires_at = NULL,
                    last_error = %s

                WHERE puuid = %s
                  AND routing_region = %s
                  AND crawl_status = 'in_progress'
                  AND lease_token = %s
                  AND lease_expires_at > CURRENT_TIMESTAMP
                """,
                (
                    max_attempts,
                    max_attempts,
                    retry_delay_seconds,
                    error,
                    puuid,
                    routing_region,
                    token,
                ),
            )

            return cursor.rowcount == 1


def renew_player_region_lease(
    puuid: str,
    routing_region: str,
    lease_token: UUID | str,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
) -> bool:
    """
    Extend an active lease.

    An already expired lease cannot be renewed.
    The worker must claim the job again instead.
    """

    _validate_identity(puuid, routing_region)
    token = _normalise_token(lease_token)
    _validate_positive_integer(lease_seconds, "lease_seconds")

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE player_regions
                SET lease_expires_at =
                    CURRENT_TIMESTAMP + (%s * INTERVAL '1 second')
                WHERE puuid = %s
                  AND routing_region = %s
                  AND crawl_status = 'in_progress'
                  AND lease_token = %s
                  AND lease_expires_at > CURRENT_TIMESTAMP
                """,
                (
                    lease_seconds,
                    puuid,
                    routing_region,
                    token,
                ),
            )

            return cursor.rowcount == 1
