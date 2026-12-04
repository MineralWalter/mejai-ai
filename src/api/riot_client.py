import os
import time
import requests
from dotenv import load_dotenv
from requests.exceptions import RequestException
from threading import Event, Lock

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
                r = requests.get(url, headers=HEADERS, params=params, timeout=10)

            except RequestException as e:
                retries += 1
                if retries > MAX_TRANSIENT_RETRIES:
                    print(f"Connection failed after retries: {e}")
                    return None

                wait = min(RETRY_BASE_DELAY * (2 ** (retries - 1)), 60)
                print(f"Connection error: {e}. Retrying in {wait}s")

                if stop_event.wait(wait):
                    return None
                continue

            if r.status_code == 200:
                try:
                    data = r.json()
                except ValueError as e:
                    print(f"Invalid JSON response: {e}")
                    stop_event.wait(REQUEST_DELAY)
                    return None

                stop_event.wait(REQUEST_DELAY)
                return data

            elif r.status_code == 401:
                print("INVALID RIOT API KEY")
                stop_event.set()
                return None

            elif r.status_code == 429:
                try:
                    wait = max(REQUEST_DELAY, float(r.headers.get("Retry-After", 10)))
                except (TypeError, ValueError):
                    wait = 10

                print(f"Rate limited. Waiting {wait}s")

                if stop_event.wait(wait):
                    return None

            elif 500 <= r.status_code < 600:
                retries += 1
                if retries > MAX_TRANSIENT_RETRIES:
                    print(f"Server error {r.status_code} after retries")
                    return None

                wait = min(RETRY_BASE_DELAY * (2 ** (retries - 1)), 60)
                print(f"Server error {r.status_code}. Retrying in {wait}s")

                if stop_event.wait(wait):
                    return None

            else:
                print(f"Request failed {r.status_code}: {url}")
                print(r.text)
                stop_event.wait(REQUEST_DELAY)
                return None

    return None

def infer_routing(match_id: str) -> str | None:

    if match_id.startswith(("KR_","JP1_")):
        return "asia"

    elif match_id.startswith(("EUW1_","EUN1_","TR1_","RU_")): # Just in case
        return "europe"

    elif match_id.startswith(("NA1_","BR1_","LA1_","LA2_")): # Just in case
        return "americas"

    elif match_id.startswith(("VN2_","SG2_","TW2_","OC1_","PH2_","TH2_")):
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
        print(f"Invalid match-list response for {puuid[:8]}")
        return None

    return result


def get_match(match_id: str) -> dict | None:

    routing = infer_routing(match_id)
    if routing is None:

        print(f"Unknown routing: {match_id}")

        return None

    url = (f"https://{routing}.api.riotgames.com/"f"lol/match/v5/matches/"f"{match_id}")
    return riot_request(url)

def get_timeline(match_id: str) -> dict | None:

    routing = infer_routing(match_id)
    if routing is None:

        print(f"Unknown routing: {match_id}")
        return None

    url = (f"https://{routing}.api.riotgames.com/"f"lol/match/v5/matches/"f"{match_id}/timeline")
    return riot_request(url)