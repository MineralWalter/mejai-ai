import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv
from requests.exceptions import RequestException
from threading import Thread, Lock, Event

load_dotenv()

API_KEY = os.getenv("RIOT_API_KEY")

if not API_KEY:
    raise RuntimeError("RIOT_API_KEY missing")

HEADERS = {"X-Riot-Token": API_KEY}

QUEUE = 420
MATCHES_PER_PLAYER = 20

REQUEST_DELAY = 1.5
MAX_TRANSIENT_RETRIES = 5
CHECKPOINT_EVERY = 100
MATCH_TARGET = 100000

MAX_TRANSIENT_RETRIES = 5

PLAYERS_FILE = "checkpoints/players_checkpoint.csv"
MATCHES_FILE = "checkpoints/matches_checkpoint.csv"
PROCESSED_FILE = "checkpoints/processed_checkpoint.csv"
QUEUE_FILE = "checkpoints/queue_checkpoint.csv"
FAILED_PLAYERS_FILE = "checkpoints/failed_players_checkpoint.csv"
FAILED_MATCH_DETAILS_FILE = "checkpoints/failed_match_details_checkpoint.csv"

stop_event = Event()
lock = Lock()


# Global crawling state

players = set()
matches = set()
queue = set()
processed_players = set()

failed_players = set()
failed_match_details = set()

attempted_match_details = set()


# API request handler

def riot_request(url: str, params=None) -> dict | None:
    transient_failures = 0

    while not stop_event.is_set():

        try:
            r = requests.get(url,headers=HEADERS,params=params,timeout=10)

        except RequestException as e:
            transient_failures += 1

            if transient_failures > MAX_TRANSIENT_RETRIES:
                print("Request failed after retries:",e)
                return None

            wait = min(5 * (2 ** (transient_failures - 1)),60)
            print(f"Connection error: {e}. Retrying in {wait}s")

            if stop_event.wait(wait):
                return None

            continue

        if r.status_code == 200:

            try:
                data = r.json()
            except ValueError:
                print(f"Invalid JSON response: {url}")
                return None

            if stop_event.wait(REQUEST_DELAY):
                return None

            return data

        elif r.status_code == 401:
            print("INVALID RIOT API KEY")
            stop_event.set()
            return None

        elif r.status_code == 429:
            try:
                wait = max(1,int(r.headers.get("Retry-After",10)))
            except (ValueError,TypeError):
                wait = 10

            print(f"Rate limited. Waiting {wait}s")

            if stop_event.wait(wait):
                return None

        elif r.status_code == 408 or 500 <= r.status_code < 600:
            transient_failures += 1

            if transient_failures > MAX_TRANSIENT_RETRIES:
                print(f"Request failed after retries: HTTP {r.status_code}")
                return None

            wait = min(5 * (2 ** (transient_failures - 1)),60)
            print(f"Server error {r.status_code}. Retrying in {wait}s")

            if stop_event.wait(wait):
                return None

        else:
            print(f"Request failed {r.status_code}: {url}")
            print(r.text)
            return None

    return None

# Checkpoint handling

def write_checkpoint(df, filepath):
    temp_path = filepath + ".tmp"
    df.to_csv(temp_path,index=False)
    os.replace(temp_path,filepath)


def save_checkpoint():
    os.makedirs("checkpoints",exist_ok=True)

    write_checkpoint(pd.DataFrame(list(players),columns=["puuid", "platform", "match_routing"]),PLAYERS_FILE)
    write_checkpoint(pd.DataFrame(list(matches),columns=["match_id"]),MATCHES_FILE)
    write_checkpoint(pd.DataFrame(list(processed_players),columns=["puuid"]),PROCESSED_FILE)
    write_checkpoint(pd.DataFrame(list(queue),columns=["puuid", "platform", "match_routing"]),QUEUE_FILE)
    write_checkpoint(pd.DataFrame(list(failed_players),columns=["puuid"]),FAILED_PLAYERS_FILE)
    write_checkpoint(pd.DataFrame(list(failed_match_details),columns=["match_id"]),FAILED_MATCH_DETAILS_FILE)

    print("Checkpoint saved |","Matches:",len(matches),"| Players:",len(players),"| Queue:",len(queue),"| Failed players:",len(failed_players),"| Failed match details:",len(failed_match_details))


# Load existing state

if os.path.exists(PLAYERS_FILE):
    df = pd.read_csv(PLAYERS_FILE)
    players = set(map(tuple,df.values))
    print("Loaded players:",len(players))


if os.path.exists(MATCHES_FILE):
    df = pd.read_csv(MATCHES_FILE)
    matches = set(df["match_id"])
    print("Loaded matches:",len(matches))


if os.path.exists(PROCESSED_FILE):
    df = pd.read_csv(PROCESSED_FILE)
    processed_players = set(df["puuid"])
    print("Loaded processed players:",len(processed_players))


if os.path.exists(QUEUE_FILE):
    df = pd.read_csv(QUEUE_FILE)
    queue = set(map(tuple,df.values))
    print("Loaded queue:",len(queue))


if os.path.exists(FAILED_PLAYERS_FILE):
    df = pd.read_csv(FAILED_PLAYERS_FILE)
    failed_players = set(df["puuid"])
    print("Loaded failed players:",len(failed_players))


if os.path.exists(FAILED_MATCH_DETAILS_FILE):
    df = pd.read_csv(FAILED_MATCH_DETAILS_FILE)
    failed_match_details = set(df["match_id"])
    print("Loaded failed match details:",len(failed_match_details))


queue.update(players)

print("Starting BFS crawler")
print("Current matches:",len(matches))
print("Target:",MATCH_TARGET)


# Build regional queues

def build_lanes():
    lanes = {
        "sea": [],
        "asia": [],
        "europe": [],
        "americas": []
    }

    for player in queue:
        puuid, platform, routing = player

        if routing in lanes and puuid not in processed_players and puuid not in failed_players:
            lanes[routing].append(player)

    return lanes


# Regional worker

def worker(routing, player_queue):

    while not stop_event.is_set():

        with lock:
            if len(matches) >= MATCH_TARGET:
                break

            if not player_queue:
                break

            puuid, platform, match_routing = player_queue.pop()

            if puuid in processed_players or puuid in failed_players:
                continue

        print(f"[{routing}] Processing player {puuid[:8]}...")


        # Player -> Match IDs

        url = f"https://{routing}.api.riotgames.com/lol/match/v5/matches/by-puuid/{puuid}/ids"
        params = {"queue":QUEUE,"count":MATCHES_PER_PLAYER}

        r = riot_request(url,params)

        if r is None:
            if stop_event.is_set():
                break

            print(f"Failed to retrieve match list for {puuid[:8]}")

            with lock:
                failed_players.add(puuid)

            continue


        # Validate match-list response

        try:
            match_ids = r.json()

            if not isinstance(match_ids,list):
                raise ValueError("Match response is not a list")

            if not all(isinstance(match_id,str) and match_id for match_id in match_ids):
                raise ValueError("Invalid match ID in response")

        except (ValueError,TypeError) as e:
            print(f"Invalid match-list response for {puuid[:8]}:",e)

            with lock:
                failed_players.add(puuid)

            continue


        # Match -> Players

        player_complete = True

        for match_id in match_ids:

            if stop_event.is_set():
                player_complete = False
                break

            with lock:
                if len(matches) >= MATCH_TARGET:
                    player_complete = False
                    break

                is_new_match = match_id not in matches

                if is_new_match:
                    matches.add(match_id)

                if match_id in attempted_match_details:
                    continue

                if not is_new_match and match_id not in failed_match_details:
                    continue

                attempted_match_details.add(match_id)


            detail_url = f"https://{match_routing}.api.riotgames.com/lol/match/v5/matches/{match_id}"
            detail = riot_request(detail_url)

            if detail is None:
                if stop_event.is_set():
                    player_complete = False
                    break

                print(f"Failed to retrieve match details: {match_id}")

                with lock:
                    failed_match_details.add(match_id)

                continue


            # Validate match details

            try:
                data = detail.json()
                participants = data["metadata"]["participants"]

                if not isinstance(participants,list) or not participants:
                    raise ValueError("Invalid participants list")

                if not all(isinstance(participant,str) and participant for participant in participants):
                    raise ValueError("Invalid participant PUUID")

            except (ValueError,KeyError,TypeError) as e:
                print(f"Invalid match details for {match_id}:",e)

                with lock:
                    failed_match_details.add(match_id)

                continue


            # Add newly discovered players

            with lock:
                failed_match_details.discard(match_id)

                for participant in participants:
                    new_player = (participant,platform,match_routing)

                    if new_player not in players:
                        players.add(new_player)
                        queue.add(new_player)


        # Do not mark an interrupted or partially processed player as completed

        if stop_event.is_set():
            break

        if not player_complete:
            break

        with lock:
            processed_players.add(puuid)

            if len(processed_players) % CHECKPOINT_EVERY == 0:
                save_checkpoint()


# Main BFS loop

while len(matches) < MATCH_TARGET and not stop_event.is_set():

    lanes = build_lanes()

    if not any(lanes.values()):
        if failed_players:
            print("No retryable players left.","Failed players:",len(failed_players))
        else:
            print("No unprocessed players left")
        break

    threads = []

    for routing in lanes:
        if not lanes[routing]:
            continue

        t = Thread(target=worker,args=(routing,lanes[routing]))
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    save_checkpoint()


# Final checkpoint and status

save_checkpoint()

if stop_event.is_set():
    print("BFS STOPPED: API-level stop condition triggered")

elif len(matches) >= MATCH_TARGET:
    print("BFS COMPLETE: Match target reached")

else:
    print("BFS COMPLETE: No eligible players left")


print("Matches:",len(matches))
print("Players:",len(players))
print("Processed:",len(processed_players))
print("Failed players:",len(failed_players))
print("Failed match details:",len(failed_match_details))