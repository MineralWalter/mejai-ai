import logging
import os
import random
from pathlib import Path
from threading import Event, Lock, Thread

import pandas as pd
import requests
from dotenv import load_dotenv
from requests.exceptions import RequestException


load_dotenv()

API_KEY = os.getenv("RIOT_API_KEY")
if not API_KEY:
    raise RuntimeError("RIOT_API_KEY missing")

HEADERS = {"X-Riot-Token": API_KEY}

QUEUE = 420
MATCHES_PER_PLAYER = 20
REQUEST_DELAY = 1.25
REQUEST_TIMEOUT = 30
MAX_RETRIES = 4
BACKOFF_BASE_SECONDS = 2
BACKOFF_MAX_SECONDS = 30
RETRY_AFTER_MAX_SECONDS = 120
CHECKPOINT_EVERY = 100
MATCH_TARGET = 100000

PLAYERS_FILE = "checkpoints/players_checkpoint.csv"
MATCHES_FILE = "checkpoints/matches_checkpoint.csv"
PROCESSED_FILE = "checkpoints/processed_checkpoint.csv"
QUEUE_FILE = "checkpoints/queue_checkpoint.csv"

stop_event = Event()
lock = Lock()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(threadName)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def retry_delay(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            return min(max(float(retry_after), 0), RETRY_AFTER_MAX_SECONDS)
        except (TypeError, ValueError):
            logger.warning("Invalid Retry-After header: %r", retry_after)

    delay = min(BACKOFF_BASE_SECONDS * (2 ** attempt), BACKOFF_MAX_SECONDS)
    return delay + random.uniform(0, 0.5)


def riot_request(url: str, params: dict | None = None):
    """Riot API request with bounded retries for transient failures."""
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
                logger.error("Request failed after %s attempts: %s", attempt + 1, exc)
                return None

            delay = retry_delay(attempt)
            logger.warning(
                "Connection error (attempt %s/%s): %s",
                attempt + 1,
                MAX_RETRIES + 1,
                exc,
            )
            if stop_event.wait(delay):
                return None
            continue

        if response.status_code == 200:
            if stop_event.wait(REQUEST_DELAY):
                return None
            return response

        if response.status_code == 401:
            logger.critical("Riot API rejected the API key (HTTP 401)")
            stop_event.set()
            return None

        if response.status_code == 429 or 500 <= response.status_code <= 599:
            if attempt >= MAX_RETRIES:
                logger.error(
                    "Request exhausted retries (HTTP %s): %s",
                    response.status_code,
                    response.url,
                )
                return None

            delay = retry_delay(attempt, response.headers.get("Retry-After"))
            logger.warning(
                "Riot API returned HTTP %s (attempt %s/%s); retrying in %.1fs",
                response.status_code,
                attempt + 1,
                MAX_RETRIES + 1,
                delay,
            )
            if stop_event.wait(delay):
                return None
            continue

        logger.error(
            "Riot API request failed with HTTP %s: %s",
            response.status_code,
            response.url,
        )
        return None

    return None


def write_checkpoint(frame: pd.DataFrame, filepath: str) -> None:
    """Atomically replace one CSV checkpoint."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")

    try:
        frame.to_csv(temp_path, index=False)
        os.replace(temp_path, path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise


def save_checkpoint() -> None:
    """Persist crawler state without exposing half-written individual files."""
    write_checkpoint(
        pd.DataFrame(
            sorted(players),
            columns=["puuid", "platform", "match_routing"],
        ),
        PLAYERS_FILE,
    )
    write_checkpoint(
        pd.DataFrame(sorted(matches), columns=["match_id"]),
        MATCHES_FILE,
    )
    write_checkpoint(
        pd.DataFrame(sorted(processed_players), columns=["puuid"]),
        PROCESSED_FILE,
    )
    write_checkpoint(
        pd.DataFrame(
            sorted(queue),
            columns=["puuid", "platform", "match_routing"],
        ),
        QUEUE_FILE,
    )

    logger.info(
        "Checkpoint saved | matches=%s | players=%s | queue=%s | processed=%s",
        len(matches),
        len(players),
        len(queue),
        len(processed_players),
    )


# Load existing state
players = set()
matches = set()
queue = set()
processed_players = set()

if os.path.exists(PLAYERS_FILE):
    df = pd.read_csv(PLAYERS_FILE)
    players = set(map(tuple, df.values))
    logger.info("Loaded players: %s", len(players))

if os.path.exists(MATCHES_FILE):
    df = pd.read_csv(MATCHES_FILE)
    matches = set(df["match_id"].dropna().astype(str))
    logger.info("Loaded matches: %s", len(matches))

if os.path.exists(PROCESSED_FILE):
    df = pd.read_csv(PROCESSED_FILE)
    processed_players = set(df["puuid"].dropna().astype(str))
    logger.info("Loaded processed players: %s", len(processed_players))

if os.path.exists(QUEUE_FILE):
    df = pd.read_csv(QUEUE_FILE)
    queue = set(map(tuple, df.values))
    logger.info("Loaded queue: %s", len(queue))

logger.info(
    "Starting BFS crawler | current_matches=%s | target=%s",
    len(matches),
    MATCH_TARGET,
)


def build_lanes():
    lanes = {
        "sea": [],
        "asia": [],
        "europe": [],
        "americas": [],
    }

    # Older checkpoints can contain players already listed as processed.
    # Remove those stale queue entries before deciding whether the crawl is done.
    stale_players = [player for player in queue if player[0] in processed_players]
    for player in stale_players:
        queue.discard(player)

    for player in queue:
        puuid, platform, routing = player
        if routing in lanes:
            lanes[routing].append(player)

    return lanes


def worker(routing, player_queue):
    while not stop_event.is_set():
        with lock:
            if len(matches) >= MATCH_TARGET or not player_queue:
                break

            puuid, platform, match_routing = player_queue.pop()
            if puuid in processed_players:
                continue

        logger.info("[%s] Processing player %s...", routing, puuid[:8])

        # Player -> Match IDs
        url = (
            f"https://{routing}.api.riotgames.com/"
            f"lol/match/v5/matches/by-puuid/{puuid}/ids"
        )
        params = {"queue": QUEUE, "count": MATCHES_PER_PLAYER}

        response = riot_request(url, params)
        if response is None:
            # A bounded retry may still fail during an outage. Stop the crawl
            # rather than immediately retrying the same queued player forever.
            # The player remains unprocessed in the checkpoint and can be
            # retried when the crawl is restarted.
            logger.error(
                "[%s] Could not fetch match IDs for player %s; stopping so the run can resume later",
                routing,
                puuid[:8],
            )
            stop_event.set()
            break

        try:
            match_ids = response.json()
        except ValueError:
            logger.exception("[%s] Invalid match-list JSON for player %s", routing, puuid[:8])
            stop_event.set()
            break

        if not isinstance(match_ids, list):
            logger.error(
                "[%s] Unexpected match-list response type for player %s: %s",
                routing,
                puuid[:8],
                type(match_ids).__name__,
            )
            stop_event.set()
            break

        # Match -> Players
        for match_id in match_ids:
            with lock:
                if len(matches) >= MATCH_TARGET:
                    break
                if match_id in matches:
                    continue
                matches.add(match_id)

            detail_url = (
                f"https://{match_routing}.api.riotgames.com/"
                f"lol/match/v5/matches/{match_id}"
            )
            detail = riot_request(detail_url)
            if detail is None:
                # Keep the discovered match ID for the separate processing
                # pipeline. This only affects crawler graph expansion.
                continue

            try:
                data = detail.json()
                participants = data["metadata"]["participants"]
            except (ValueError, KeyError, TypeError):
                logger.exception("Invalid match detail response for %s", match_id)
                continue

            with lock:
                for participant in participants:
                    new_player = (participant, platform, match_routing)
                    if new_player not in players:
                        players.add(new_player)
                        queue.add(new_player)

        with lock:
            processed_players.add(puuid)
            queue.discard((puuid, platform, match_routing))
            if len(processed_players) % CHECKPOINT_EVERY == 0:
                save_checkpoint()


def main():
    while len(matches) < MATCH_TARGET and not stop_event.is_set():
        lanes = build_lanes()
        threads = []

        for routing, player_items in lanes.items():
            if not player_items:
                continue

            thread = Thread(
                target=worker,
                args=(routing, player_items),
                name=f"crawler-{routing}",
            )
            thread.start()
            threads.append(thread)

        for thread in threads:
            thread.join()

        save_checkpoint()

        if sum(len(items) for items in lanes.values()) == 0:
            logger.info("Queue empty")
            break

    save_checkpoint()
    logger.info(
        "BFS finished | matches=%s | players=%s | processed=%s | stopped=%s",
        len(matches),
        len(players),
        len(processed_players),
        stop_event.is_set(),
    )


if __name__ == "__main__":
    main()
