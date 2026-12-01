import logging
import math
import os
from pathlib import Path
from threading import Thread

import pandas as pd

from src.api.riot_client import stop_event
from src.parquet_writer import is_batch_complete, save_match_batch
from src.process_match import process_match


MATCHES_FILE = os.getenv("MEJAI_MATCHES_CHECKPOINT", "checkpoints/matches_checkpoint.csv")
BATCH_SIZE = 100
LANES = {
    "sea": ("VN2_", "SG2_", "TW2_", "OC1_", "PH2_", "TH2_"),
    "asia": ("KR_", "JP1_"),
    "europe": ("EUW1_", "EUN1_", "TR1_", "RU_"),
    "americas": ("NA1_", "BR1_", "LA1_", "LA2_"),
}

TEST_LIMIT = None
logger = logging.getLogger(__name__)


def configure_logging():
    """Configure readable console logs for the collection run."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(threadName)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_match_ids() -> list[str]:
    if not Path(MATCHES_FILE).is_file():
        raise FileNotFoundError(
            f"Match checkpoint not found: {MATCHES_FILE}. Run the crawler first."
        )

    df = pd.read_csv(MATCHES_FILE)
    if "match_id" not in df.columns:
        raise ValueError(f"Expected a 'match_id' column in {MATCHES_FILE}")

    match_ids = df["match_id"].dropna().astype(str).drop_duplicates().tolist()
    return match_ids


def assign_lane(match_id: str) -> str | None:
    for lane, prefixes in LANES.items():
        if match_id.startswith(prefixes):
            return lane
    return None


def split_lanes(match_ids: list[str]) -> dict[str, list[str]]:
    lanes = {lane: [] for lane in LANES}
    unknown_ids = []

    for match_id in match_ids:
        lane = assign_lane(match_id)
        if lane is None:
            unknown_ids.append(match_id)
        else:
            lanes[lane].append(match_id)

    if unknown_ids:
        logger.warning(
            "Skipping %s match IDs with unknown routing. Examples: %s",
            len(unknown_ids),
            unknown_ids[:5],
        )

    return lanes


def batch_exists(lane: str, batch_id: int, expected_match_ids: list[str]) -> bool:
    """Check completion and verify that the stored batch matches these IDs."""
    return is_batch_complete(lane, batch_id, expected_match_ids)


def process_lane(lane: str, match_ids: list[str]) -> None:
    total_batches = math.ceil(len(match_ids) / BATCH_SIZE)
    logger.info("[%s] %s matches | %s batches", lane, len(match_ids), total_batches)

    for batch_id in range(total_batches):
        if stop_event.is_set():
            logger.warning("[%s] Stop requested; leaving remaining batches untouched", lane)
            return

        start = batch_id * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(match_ids))
        current_batch = match_ids[start:end]

        if batch_exists(lane, batch_id, current_batch):
            logger.info("[%s] Batch %s already complete; skipping", lane, batch_id)
            continue

        logger.info("[%s] Starting batch %s (%s matches)", lane, batch_id, len(current_batch))

        batch_matches = []
        batch_participants = []
        batch_snapshots = []
        batch_events = []
        failed_match_ids = []
        timeline_missing_match_ids = []
        timeline_error_match_ids = []

        for index, match_id in enumerate(current_batch, start=1):
            if stop_event.is_set():
                logger.warning(
                    "[%s] Stop requested during batch %s; batch was not committed",
                    lane,
                    batch_id,
                )
                return

            if index == 1 or index % 10 == 0:
                logger.info(
                    "[%s] Batch %s progress: %s/%s",
                    lane,
                    batch_id,
                    index,
                    len(current_batch),
                )

            try:
                result = process_match(match_id)
            except Exception:
                logger.exception(
                    "[%s] Unexpected failure processing match %s",
                    lane,
                    match_id,
                )
                failed_match_ids.append(match_id)
                continue

            if result is None:
                if stop_event.is_set():
                    logger.warning(
                        "[%s] API requested shutdown during batch %s",
                        lane,
                        batch_id,
                    )
                    return

                failed_match_ids.append(match_id)
                continue

            batch_matches.append(result["match"])
            batch_participants.extend(result["participants"])
            batch_snapshots.extend(result["snapshots"])
            batch_events.extend(result["events"])

            timeline_status = result.get("timeline_status", "available")
            if timeline_status == "missing":
                timeline_missing_match_ids.append(match_id)
            elif timeline_status == "extraction_failed":
                timeline_error_match_ids.append(match_id)

        try:
            manifest = save_match_batch(
                matches=batch_matches,
                participants=batch_participants,
                snapshots=batch_snapshots,
                events=batch_events,
                batch_id=batch_id,
                lane=lane,
                expected_match_count=len(current_batch),
                expected_match_ids=current_batch,
                failed_match_ids=failed_match_ids,
                timeline_missing_match_ids=timeline_missing_match_ids,
                timeline_error_match_ids=timeline_error_match_ids,
            )
        except Exception:
            logger.exception(
                "[%s] Could not save batch %s. It will be retried next run.",
                lane,
                batch_id,
            )
            return

        logger.info(
            "[%s] Batch %s saved | complete=%s | matches=%s/%s | "
            "participants=%s | snapshots=%s | events=%s | "
            "failed_matches=%s | missing_timelines=%s | timeline_errors=%s",
            lane,
            batch_id,
            manifest["complete"],
            len(batch_matches),
            len(current_batch),
            len(batch_participants),
            len(batch_snapshots),
            len(batch_events),
            len(failed_match_ids),
            len(timeline_missing_match_ids),
            len(timeline_error_match_ids),
        )

    logger.info("[%s] Processing loop finished", lane)


def main() -> None:
    configure_logging()

    match_ids = load_match_ids()
    if TEST_LIMIT is not None:
        match_ids = match_ids[:TEST_LIMIT]

    logger.info("Loaded %s unique match IDs", len(match_ids))
    lanes = split_lanes(match_ids)

    threads = []
    for lane, ids in lanes.items():
        if not ids:
            continue

        thread = Thread(
            target=process_lane,
            args=(lane, ids),
            name=f"riot-{lane}",
        )
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    if stop_event.is_set():
        logger.warning("Collection stopped before all lanes finished")
    else:
        logger.info("All lane processing loops finished")


if __name__ == "__main__":
    main()
