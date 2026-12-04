
from src.database.postgres_client import get_connection


VALID_REGIONS = {"sea", "asia", "europe", "americas"}


def _get_status_counts(cursor, query, routing_region):
    cursor.execute(query, (routing_region,))

    counts = {}

    for status, count in cursor.fetchall():
        status = status or "missing_processing_record"
        counts[status] = count

    return {
        "total": sum(counts.values()),
        "by_status": dict(sorted(counts.items())),
    }


def get_pipeline_status(routing_region):
    """Return processing counts for all three pipeline stages."""

    if routing_region not in VALID_REGIONS:
        raise ValueError(f"Invalid routing region: {routing_region}")

    with get_connection() as connection:
        with connection.cursor() as cursor:

            # Player discovery queue
            discovery = _get_status_counts(
                cursor,
                """
                SELECT
                    crawl_status,
                    COUNT(*)
                FROM player_regions
                WHERE routing_region = %s
                GROUP BY crawl_status
                """,
                routing_region,
            )

            # Match-data queue
            match_data = _get_status_counts(
                cursor,
                """
                SELECT
                    mp.match_data_status,
                    COUNT(*)
                FROM matches m
                LEFT JOIN match_processing mp USING (match_id)
                WHERE m.routing_region = %s
                GROUP BY mp.match_data_status
                """,
                routing_region,
            )

            # Timeline queue
            timeline = _get_status_counts(
                cursor,
                """
                SELECT
                    mp.timeline_status,
                    COUNT(*)
                FROM matches m
                LEFT JOIN match_processing mp USING (match_id)
                WHERE m.routing_region = %s
                GROUP BY mp.timeline_status
                """,
                routing_region,
            )

    return {
        "region": routing_region,
        "player_discovery": discovery,
        "match_data": match_data,
        "timeline": timeline,
    }
