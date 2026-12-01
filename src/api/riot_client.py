import logging
import os
import random
import time
from threading import Event
from typing import Any

import requests
from dotenv import load_dotenv
from requests.exceptions import RequestException


load_dotenv()

API_KEY = os.getenv("RIOT_API_KEY")
if not API_KEY:
    raise RuntimeError("RIOT_API_KEY missing")

HEADERS = {"X-Riot-Token": API_KEY}
REQUEST_DELAY = 1.5
REQUEST_TIMEOUT = 15
MAX_RETRIES = 4
BACKOFF_BASE_SECONDS = 2
BACKOFF_MAX_SECONDS = 30
RETRY_AFTER_MAX_SECONDS = 120

stop_event = Event()
logger = logging.getLogger(__name__)


def _retry_delay(attempt: int, retry_after: str | None = None) -> float:
    """Return a bounded delay, preferring Riot's Retry-After header."""
    if retry_after:
        try:
            return min(max(float(retry_after), 0), RETRY_AFTER_MAX_SECONDS)
        except (TypeError, ValueError):
            logger.warning("Invalid Retry-After header: %r", retry_after)

    exponential = min(
        BACKOFF_BASE_SECONDS * (2 ** attempt),
        BACKOFF_MAX_SECONDS,
    )
    # Small jitter helps avoid repeatedly synchronising requests after an outage.
    return exponential + random.uniform(0, 0.5)


def _wait_before_retry(delay: float) -> bool:
    """Wait unless shutdown was requested; return True when stopped."""
    logger.warning("Retrying Riot API request in %.1f seconds", delay)
    return stop_event.wait(delay)


def riot_request(url: str, params: dict | None = None) -> dict | list | None:
    """
    Make a Riot API request with bounded retries.

    Retries connection/time-out failures, HTTP 429, and HTTP 5xx responses.
    Permanent 4xx responses stop immediately. The API key is sent only in
    the request header and is never written to logs.
    """
    for attempt in range(MAX_RETRIES + 1):
        if stop_event.is_set():
            return None

        try:
            response = requests.get(
                url,
                headers=HEADERS,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )
        except RequestException as exc:
            if attempt >= MAX_RETRIES:
                logger.error(
                    "Riot API request failed after %s attempts: %s",
                    attempt + 1,
                    exc,
                )
                return None

            delay = _retry_delay(attempt)
            logger.warning(
                "Riot API connection error (attempt %s/%s): %s",
                attempt + 1,
                MAX_RETRIES + 1,
                exc,
            )
            if _wait_before_retry(delay):
                return None
            continue

        if response.status_code == 200:
            try:
                payload: Any = response.json()
            except ValueError as exc:
                if attempt >= MAX_RETRIES:
                    logger.error(
                        "Riot API returned invalid JSON after %s attempts: %s",
                        attempt + 1,
                        exc,
                    )
                    return None

                logger.warning(
                    "Riot API returned invalid JSON (attempt %s/%s)",
                    attempt + 1,
                    MAX_RETRIES + 1,
                )
                if _wait_before_retry(_retry_delay(attempt)):
                    return None
                continue

            # Preserve the existing per-request throttle after successful calls.
            if stop_event.wait(REQUEST_DELAY):
                return None
            return payload

        if response.status_code == 401:
            logger.critical("Riot API rejected the API key (HTTP 401)")
            stop_event.set()
            return None

        if response.status_code == 429 or 500 <= response.status_code <= 599:
            if attempt >= MAX_RETRIES:
                logger.error(
                    "Riot API request exhausted retries (HTTP %s): %s",
                    response.status_code,
                    response.url,
                )
                return None

            retry_after = response.headers.get("Retry-After")
            delay = _retry_delay(attempt, retry_after)
            logger.warning(
                "Riot API returned HTTP %s (attempt %s/%s)",
                response.status_code,
                attempt + 1,
                MAX_RETRIES + 1,
            )
            if _wait_before_retry(delay):
                return None
            continue

        # 403, 404, and other client errors are not normally fixed by retrying.
        logger.error(
            "Riot API request failed with HTTP %s: %s",
            response.status_code,
            response.url,
        )
        return None

    return None


def infer_routing(match_id: str) -> str | None:
    if match_id.startswith(("KR_", "JP1_")):
        return "asia"

    if match_id.startswith(("EUW1_", "EUN1_", "TR1_", "RU_")):
        return "europe"

    if match_id.startswith(("NA1_", "BR1_", "LA1_", "LA2_")):
        return "americas"

    if match_id.startswith(("VN2_", "SG2_", "TW2_", "OC1_", "PH2_", "TH2_")):
        return "sea"

    return None


def _match_url(match_id: str, suffix: str = "") -> str | None:
    routing = infer_routing(match_id)
    if routing is None:
        logger.error("Unknown routing for match ID %s", match_id)
        return None

    return (
        f"https://{routing}.api.riotgames.com/"
        f"lol/match/v5/matches/{match_id}{suffix}"
    )


def get_match(match_id: str) -> dict | None:
    url = _match_url(match_id)
    if url is None:
        return None
    result = riot_request(url)
    return result if isinstance(result, dict) else None


def get_timeline(match_id: str) -> dict | None:
    url = _match_url(match_id, "/timeline")
    if url is None:
        return None
    result = riot_request(url)
    return result if isinstance(result, dict) else None
