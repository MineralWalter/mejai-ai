
from typing import Any
from uuid import UUID

from psycopg.rows import dict_row

from src.database.postgres_client import get_connection


VALID_REGIONS = {"sea", "asia", "europe", "americas"}

DEFAULT_LEASE_SECONDS = 300
DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_RETRY_DELAY_SECONDS = 60


TASKS = {
    "expansion": {
        "table": "matches",
        "status": "expansion_status",
        "attempts": "expansion_attempts",
        "next_attempt": "next_expansion_at",
        "last_attempt": "last_expansion_attempt_at",
        "lease_token": "expansion_lease_token",
        "lease_expires": "expansion_lease_expires_at",
        "completed_at": "expansion_completed_at",
        "last_error": "last_expansion_error",
        "join": "",
        "region_expr": "t.routing_region",
        "region_return": "t.routing_region",
        "order_expr": "t.discovered_at",
        "region_required": True,
    },
    "match_data": {
        "table": "match_processing",
        "status": "match_data_status",
        "attempts": "match_data_attempts",
        "next_attempt": "next_match_data_at",
        "last_attempt": "match_data_last_attempt_at",
        "lease_token": "match_data_lease_token",
        "lease_expires": "match_data_lease_expires_at",
        "completed_at": "match_data_completed_at",
        "last_error": "match_data_last_error",
        "join": "JOIN matches AS m ON m.match_id = t.match_id",
        "region_expr": "m.routing_region",
        "region_return": "(SELECT m.routing_region FROM matches AS m WHERE m.match_id = t.match_id)",
        "order_expr": "m.discovered_at",
        "region_required": False,
    },
    "timeline": {
        "table": "match_processing",
        "status": "timeline_status",
        "attempts": "timeline_attempts",
        "next_attempt": "next_timeline_at",
        "last_attempt": "timeline_last_attempt_at",
        "lease_token": "timeline_lease_token",
        "lease_expires": "timeline_lease_expires_at",
        "completed_at": "timeline_completed_at",
        "last_error": "timeline_last_error",
        "join": "JOIN matches AS m ON m.match_id = t.match_id",
        "region_expr": "m.routing_region",
        "region_return": "(SELECT m.routing_region FROM matches AS m WHERE m.match_id = t.match_id)",
        "order_expr": "m.discovered_at",
        "region_required": False,
    },
}


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_nonnegative_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_match_id(match_id: str) -> None:
    if not isinstance(match_id, str) or not match_id.strip():
        raise ValueError("match_id must be a non-empty string")


def _validate_region(routing_region: str) -> None:
    if routing_region not in VALID_REGIONS:
        raise ValueError(f"Invalid routing region: {routing_region}")


def _normalise_token(token: UUID | str) -> UUID:
    try:
        return token if isinstance(token, UUID) else UUID(str(token))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid lease token") from exc


def _get_task(task_name: str) -> dict[str, Any]:
    try:
        return TASKS[task_name]
    except KeyError as exc:
        raise ValueError(f"Unknown match task: {task_name}") from exc


def _claim_task(
    task_name: str,
    routing_region: str | None = None,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> dict[str, Any] | None:
    """Claim one pending or expired task and return its new lease."""

    config = _get_task(task_name)

    _validate_positive_integer(lease_seconds, "lease_seconds")
    _validate_positive_integer(max_attempts, "max_attempts")

    if config["region_required"] and routing_region is None:
        raise ValueError(f"{task_name} requires a routing_region")

    if routing_region is not None:
        _validate_region(routing_region)

    table = config["table"]
    status = config["status"]
    attempts = config["attempts"]
    next_attempt = config["next_attempt"]
    lease_expires = config["lease_expires"]
    lease_token = config["lease_token"]
    last_attempt = config["last_attempt"]
    last_error = config["last_error"]

    region_filter = ""
    region_params = []

    if routing_region is not None:
        region_filter = f"AND {config['region_expr']} = %s"
        region_params.append(routing_region)

    # The cleanup UPDATE cannot directly use the join from the claim query.
    # Use EXISTS for metadata/timeline jobs, which belong to match_processing.
    cleanup_region_filter = ""
    cleanup_params = [max_attempts, max_attempts]

    if routing_region is not None:
        if task_name == "expansion":
            cleanup_region_filter = "AND t.routing_region = %s"
        else:
            cleanup_region_filter = """
                AND EXISTS (
                    SELECT 1
                    FROM matches AS m
                    WHERE m.match_id = t.match_id
                      AND m.routing_region = %s
                )
            """
        cleanup_params.append(routing_region)

    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:

            # Mark exhausted jobs as failed within the selected region.
            cursor.execute(
                f"""
                UPDATE {table} AS t
                SET
                    {status} = 'failed',
                    {lease_token} = NULL,
                    {lease_expires} = NULL,
                    {last_error} = COALESCE(
                        {last_error},
                        'Lease expired after maximum attempts'
                    )
                WHERE (
                    ({status} = 'pending' AND {attempts} >= %s)
                    OR (
                        {status} = 'in_progress'
                        AND {lease_expires} <= CURRENT_TIMESTAMP
                        AND {attempts} >= %s
                    )
                )
                {cleanup_region_filter}
                """,
                tuple(cleanup_params),
            )

            # Claim one eligible job without blocking other workers.
            cursor.execute(
                f"""
                WITH candidate AS (
                    SELECT t.match_id
                    FROM {table} AS t
                    {config['join']}
                    WHERE t.{attempts} < %s
                      AND (
                          (
                              t.{status} = 'pending'
                              AND t.{next_attempt} <= CURRENT_TIMESTAMP
                          )
                          OR (
                              t.{status} = 'in_progress'
                              AND t.{lease_expires} <= CURRENT_TIMESTAMP
                          )
                      )
                      {region_filter}
                    ORDER BY
                        CASE
                            WHEN t.{status} = 'pending'
                                THEN t.{next_attempt}
                            ELSE t.{lease_expires}
                        END,
                        {config['order_expr']},
                        t.match_id
                    FOR UPDATE OF t SKIP LOCKED
                    LIMIT 1
                )
                UPDATE {table} AS t
                SET
                    {status} = 'in_progress',
                    {attempts} = t.{attempts} + 1,
                    {last_attempt} = CURRENT_TIMESTAMP,
                    {lease_token} = gen_random_uuid(),
                    {lease_expires} =
                        CURRENT_TIMESTAMP + (%s * INTERVAL '1 second'),
                    {last_error} = NULL
                FROM candidate AS c
                WHERE t.match_id = c.match_id
                RETURNING
                    t.match_id,
                    {config['region_return']} AS routing_region,
                    t.{status} AS status,
                    t.{attempts} AS attempt_count,
                    t.{lease_token} AS lease_token,
                    t.{lease_expires} AS lease_expires_at
                """,
                (max_attempts, *region_params, lease_seconds),
            )

            return cursor.fetchone()


def _complete_task(
    task_name: str,
    match_id: str,
    lease_token: UUID | str,
) -> bool:
    """Complete a task only when its lease token is still valid."""

    config = _get_task(task_name)
    _validate_match_id(match_id)
    token = _normalise_token(lease_token)

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                UPDATE {config['table']}
                SET
                    {config['status']} = 'completed',
                    {config['completed_at']} = CURRENT_TIMESTAMP,
                    {config['lease_token']} = NULL,
                    {config['lease_expires']} = NULL,
                    {config['last_error']} = NULL
                WHERE match_id = %s
                  AND {config['status']} = 'in_progress'
                  AND {config['lease_token']} = %s
                  AND {config['lease_expires']} > CURRENT_TIMESTAMP
                """,
                (match_id, token),
            )
            return cursor.rowcount == 1


def _fail_task(
    task_name: str,
    match_id: str,
    lease_token: UUID | str,
    error: str,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay_seconds: int = DEFAULT_RETRY_DELAY_SECONDS,
) -> bool:
    """Return a failed task to pending, or mark it failed after max attempts."""

    config = _get_task(task_name)
    _validate_match_id(match_id)
    token = _normalise_token(lease_token)

    _validate_positive_integer(max_attempts, "max_attempts")
    _validate_nonnegative_integer(retry_delay_seconds, "retry_delay_seconds")

    if not isinstance(error, str) or not error.strip():
        raise ValueError("error must be a non-empty string")

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                UPDATE {config['table']}
                SET
                    {config['status']} = CASE
                        WHEN {config['attempts']} >= %s THEN 'failed'
                        ELSE 'pending'
                    END,
                    {config['next_attempt']} = CASE
                        WHEN {config['attempts']} >= %s
                            THEN {config['next_attempt']}
                        ELSE CURRENT_TIMESTAMP + (%s * INTERVAL '1 second')
                    END,
                    {config['lease_token']} = NULL,
                    {config['lease_expires']} = NULL,
                    {config['last_error']} = %s
                WHERE match_id = %s
                  AND {config['status']} = 'in_progress'
                  AND {config['lease_token']} = %s
                  AND {config['lease_expires']} > CURRENT_TIMESTAMP
                """,
                (
                    max_attempts,
                    max_attempts,
                    retry_delay_seconds,
                    error,
                    match_id,
                    token,
                ),
            )
            return cursor.rowcount == 1


def _renew_task_lease(
    task_name: str,
    match_id: str,
    lease_token: UUID | str,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
) -> bool:
    """Extend an active lease. Expired leases cannot be renewed."""

    config = _get_task(task_name)
    _validate_match_id(match_id)
    token = _normalise_token(lease_token)
    _validate_positive_integer(lease_seconds, "lease_seconds")

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                f"""
                UPDATE {config['table']}
                SET {config['lease_expires']} =
                    CURRENT_TIMESTAMP + (%s * INTERVAL '1 second')
                WHERE match_id = %s
                  AND {config['status']} = 'in_progress'
                  AND {config['lease_token']} = %s
                  AND {config['lease_expires']} > CURRENT_TIMESTAMP
                """,
                (lease_seconds, match_id, token),
            )
            return cursor.rowcount == 1


# Match expansion queue

def claim_match_expansion(
    routing_region: str,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> dict[str, Any] | None:
    _validate_region(routing_region)
    return _claim_task("expansion", routing_region, lease_seconds, max_attempts)


def complete_match_expansion(match_id: str, lease_token: UUID | str) -> bool:
    return _complete_task("expansion", match_id, lease_token)


def fail_match_expansion(
    match_id: str,
    lease_token: UUID | str,
    error: str,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay_seconds: int = DEFAULT_RETRY_DELAY_SECONDS,
) -> bool:
    return _fail_task(
        "expansion", match_id, lease_token, error,
        max_attempts, retry_delay_seconds,
    )


def renew_match_expansion_lease(
    match_id: str,
    lease_token: UUID | str,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
) -> bool:
    return _renew_task_lease("expansion", match_id, lease_token, lease_seconds)


# Match metadata processing queue

def claim_match_data(
    routing_region: str | None = None,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> dict[str, Any] | None:
    return _claim_task("match_data", routing_region, lease_seconds, max_attempts)


def complete_match_data(match_id: str, lease_token: UUID | str) -> bool:
    return _complete_task("match_data", match_id, lease_token)


def fail_match_data(
    match_id: str,
    lease_token: UUID | str,
    error: str,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay_seconds: int = DEFAULT_RETRY_DELAY_SECONDS,
) -> bool:
    return _fail_task(
        "match_data", match_id, lease_token, error,
        max_attempts, retry_delay_seconds,
    )


def renew_match_data_lease(
    match_id: str,
    lease_token: UUID | str,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
) -> bool:
    return _renew_task_lease("match_data", match_id, lease_token, lease_seconds)


# Timeline processing queue

def claim_timeline(
    routing_region: str | None = None,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> dict[str, Any] | None:
    return _claim_task("timeline", routing_region, lease_seconds, max_attempts)


def complete_timeline(match_id: str, lease_token: UUID | str) -> bool:
    return _complete_task("timeline", match_id, lease_token)


def fail_timeline(
    match_id: str,
    lease_token: UUID | str,
    error: str,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay_seconds: int = DEFAULT_RETRY_DELAY_SECONDS,
) -> bool:
    return _fail_task(
        "timeline", match_id, lease_token, error,
        max_attempts, retry_delay_seconds,
    )


def renew_timeline_lease(
    match_id: str,
    lease_token: UUID | str,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
) -> bool:
    return _renew_task_lease("timeline", match_id, lease_token, lease_seconds)
