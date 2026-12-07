
import logging
import os
import requests

from dotenv import load_dotenv
from requests.exceptions import RequestException
from threading import Event, Lock


logger = logging.getLogger(__name__)

load_dotenv()

API_KEY = os.getenv("RIOT_API_KEY")

if not API_KEY:
    raise RuntimeError("RIOT_API_KEY missing")

HEADERS = {
    "X-Riot-Token": API_KEY
}


REQUEST_DELAY = 1.5
MAX_TRANSIENT_RETRIES = 5
RETRY_BASE_DELAY = 5

stop_event = Event()
request_lock = Lock()


def riot_request(url: str, params=None) -> dict | None:
    retries = 0

    # Shared lock coordinates requests across all regional threads.
    with request_lock:
        while not stop_event.is_set():
            try:
                response = requests.get(
                    url,
                    headers=HEADERS,
                    params=params,
                    timeout=10,
                )

            except RequestException as exc:
                retries += 1

                if retries > MAX_TRANSIENT_RETRIES:
                    logger.error(
                        "Connection failed after retries | attempts=%s | error=%s",
                        retries,
                        exc,
                    )
                    return None

                wait = min(
                    RETRY_BASE_DELAY * (2 ** (retries - 1)),
                    60,
                )

                logger.warning(
                    "Riot API connection error | attempt=%s/%s | "
                    "retry_in_seconds=%s | error=%s",
                    retries,
                    MAX_TRANSIENT_RETRIES,
                    wait,
                    exc,
                )

                if stop_event.wait(wait):
                    return None

                continue

            if response.status_code == 200:
                try:
                    data = response.json()

                except ValueError as exc:
                    logger.warning(
                        "Invalid JSON response from Riot API | error=%s",
                        exc,
                    )
                    stop_event.wait(REQUEST_DELAY)
                    return None

                stop_event.wait(REQUEST_DELAY)
                return data

            elif response.status_code == 401:
                logger.error(
                    "Riot API authentication failed (401). "
                    "Stopping further requests."
                )
                stop_event.set()
                return None

            elif response.status_code == 429:
                try:
                    wait = max(
                        REQUEST_DELAY,
                        float(response.headers.get("Retry-After", 10)),
                    )
                except (TypeError, ValueError):
                    wait = 10

                logger.warning(
                    "Riot API rate limited | retry_in_seconds=%s",
                    wait,
                )

                if stop_event.wait(wait):
                    return None

            elif 500 <= response.status_code < 600:
                retries += 1

                if retries > MAX_TRANSIENT_RETRIES:
                    logger.error(
                        "Riot API server error after retries | "
                        "status=%s | attempts=%s",
                        response.status_code,
                        retries,
                    )
                    return None

                wait = min(
                    RETRY_BASE_DELAY * (2 ** (retries - 1)),
                    60,
                )

                logger.warning(
                    "Riot API server error | status=%s | "
                    "attempt=%s/%s | retry_in_seconds=%s",
                    response.status_code,
                    retries,
                    MAX_TRANSIENT_RETRIES,
                    wait,
                )

                if stop_event.wait(wait):
                    return None

            else:
                logger.error(
                    "Riot API request failed | status=%s | response=%s",
                    response.status_code,
                    response.text[:500],
                )
                stop_event.wait(REQUEST_DELAY)
                return None

    return None


def infer_routing(match_id: str) -> str | None:

    if match_id.startswith(("KR_", "JP1_")):
        return "asia"

    elif match_id.startswith(("EUW1_", "EUN1_", "TR1_", "RU_")):
        return "europe"

    elif match_id.startswith(("NA1_", "BR1_", "LA1_", "LA2_")):
        return "americas"

    elif match_id.startswith(("VN2_", "SG2_", "TW2_", "OC1_", "PH2_", "TH2_")):
        return "sea"

    return None


def get_match_ids(
    puuid: str,
    routing_region: str,
    queue_id: int = 420,
    count: int = 20,
) -> list[str] | None:
    """Retrieve match IDs for one player in a routing region."""

    valid_regions = {"sea", "asia", "europe", "americas"}

    if not isinstance(puuid, str) or not puuid.strip():
        raise ValueError("puuid must be a non-empty string")

    if routing_region not in valid_regions:
        raise ValueError(f"Invalid routing region: {routing_region}")

    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("count must be a positive integer")

    if not isinstance(queue_id, int) or isinstance(queue_id, bool):
        raise ValueError("queue_id must be an integer")

    url = (
        f"https://{routing_region}.api.riotgames.com/"
        f"lol/match/v5/matches/by-puuid/{puuid}/ids"
    )

    result = riot_request(
        url,
        params={"queue": queue_id, "count": count},
    )

    if result is None:
        return None

    if not isinstance(result, list) or not all(
        isinstance(match_id, str) and match_id
        for match_id in result
    ):
        logger.warning(
            "Invalid match-list response | region=%s | player=%s",
            routing_region,
            puuid[:8],
        )
        return None

    return result


def get_match(match_id: str) -> dict | None:
    routing = infer_routing(match_id)

    if routing is None:
        logger.warning(
            "Unknown match routing | match_id=%s",
            match_id,
        )
        return None

    url = (
        f"https://{routing}.api.riotgames.com/"
        f"lol/match/v5/matches/{match_id}"
    )

    return riot_request(url)


def get_timeline(match_id: str) -> dict | None:
    routing = infer_routing(match_id)

    if routing is None:
        logger.warning(
            "Unknown timeline routing | match_id=%s",
            match_id,
        )
        return None

    url = (
        f"https://{routing}.api.riotgames.com/"
        f"lol/match/v5/matches/{match_id}/timeline"
    )

    return riot_request(url)
