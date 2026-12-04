
from src.api.riot_client import get_match, get_timeline

from src.extractors.extract_match import (
    extract_match,
    extract_participants,
)

from src.extractors.extract_snapshots import extract_snapshots
from src.extractors.extract_events import extract_events


def process_match_data(match_id: str) -> dict | None:
    """Fetch and extract match metadata and participants."""

    match_json = get_match(match_id)

    if match_json is None:
        print(f"Failed match fetch: {match_id}")
        return None

    try:
        match_data = extract_match(match_json)
        participant_data = extract_participants(match_json)

        if match_data["match_id"] != match_id:
            raise ValueError("Returned match ID does not match request")

        if not participant_data:
            raise ValueError("No participants found")

        return {
            "match": match_data,
            "participants": participant_data,
        }

    except Exception as e:
        print(f"Match-data extraction failed {match_id}: {e}")
        return None


def process_timeline(match_id: str) -> dict | None:
    """Fetch and extract timeline snapshots and events."""

    timeline_json = get_timeline(match_id)

    if timeline_json is None:
        print(f"Failed timeline fetch: {match_id}")
        return None

    try:
        return {
            "snapshots": extract_snapshots(timeline_json, match_id),
            "events": extract_events(timeline_json, match_id),
        }

    except Exception as e:
        print(f"Timeline extraction failed {match_id}: {e}")
        return None


def process_match(match_id: str) -> dict | None:
    """
    Legacy combined interface retained for the existing main.py.
    New queue workers will call the two independent functions.
    """

    match_data = process_match_data(match_id)

    if match_data is None:
        return None

    timeline_data = process_timeline(match_id)

    if timeline_data is None:
        timeline_data = {
            "snapshots": [],
            "events": [],
        }

    return {
        **match_data,
        **timeline_data,
    }
