import logging

from src.api.riot_client import get_match, get_timeline
from src.extractors.extract_match import extract_match, extract_participants
from src.extractors.extract_snapshots import extract_snapshots
from src.extractors.extract_events import extract_events


logger = logging.getLogger(__name__)


def process_match(match_id: str) -> dict | None:
    """
    Fetch and process one Riot match.

    Returns the match and extracted rows. timeline_status distinguishes a
    usable timeline from a fetch gap or an extraction error; match metadata is
    retained when the timeline cannot be used.

    Returns None when the match itself cannot be fetched or extracted.
    """
    match_json = get_match(match_id)
    if match_json is None:
        logger.warning("Match fetch failed: %s", match_id)
        return None

    try:
        match_data = extract_match(match_json)
        participant_data = extract_participants(match_json)
    except Exception:
        logger.exception("Match extraction failed: %s", match_id)
        return None

    timeline_json = get_timeline(match_id)
    if timeline_json is None:
        logger.warning("Timeline unavailable; preserving match metadata: %s", match_id)
        return {
            "match": match_data,
            "participants": participant_data,
            "snapshots": [],
            "events": [],
            "timeline_status": "missing",
        }

    try:
        snapshot_data = extract_snapshots(timeline_json, match_id)
        event_data = extract_events(timeline_json, match_id)
    except Exception:
        logger.exception("Timeline extraction failed: %s", match_id)
        return {
            "match": match_data,
            "participants": participant_data,
            "snapshots": [],
            "events": [],
            "timeline_status": "extraction_failed",
        }

    return {
        "match": match_data,
        "participants": participant_data,
        "snapshots": snapshot_data,
        "events": event_data,
        "timeline_status": "available",
    }
