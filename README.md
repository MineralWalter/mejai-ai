# Analysing High-Risk, High-Reward Game Decisions Using Matched Game States

This project looks at whether **Mejai's Soulstealer** is only bought in games where the player's team is already ahead, or whether purchases are also associated with higher win rates in closer or losing game states.

It started as a League of Legends research project and has since grown to include the collection pipeline behind the analysis. The repository contains the Riot API workers, Parquet datasets, PostgreSQL job tracking, DuckDB queries, purchase-lifecycle reconstruction, feature engineering and matched analysis. I also use a small local language model to choose a limited number of follow-up analyses. The calculations themselves are handled in Python.

The research results documented here use a fixed cohort of **80,821 eligible matches**. The manifest is generated locally and is not tracked in Git. The builder now applies a UTC window from **1 January 2025 (inclusive) to 1 August 2026 (exclusive)** and compares the eligible match IDs with the existing manifest before replacing it. If the eligible set changes, the rebuild stops instead of silently changing the study. Keep the existing manifest in place: it is the baseline for that check. The current manifest contains 80,869 match rows, including 45 later-collected matches that are retained as ineligible because they fall outside the research window.

> **Important:** this is an observational study. Reported differences are associations within matched comparisons and should not be interpreted as causal effects of purchasing Mejai's Soulstealer.

---

## Contents

- [Project Overview](#project-overview)
- [Business Context and Possible Use](#business-context-and-possible-use)
- [External Feedback](#external-feedback)
- [Dataset](#dataset)
- [Research Design](#research-design)
- [Primary Matching Strategy](#primary-matching-strategy)
- [Primary Results](#primary-results)
- [Balance and Robustness](#balance-and-robustness)
- [AI-Assisted Exploratory Analysis](#ai-assisted-exploratory-analysis)
- [Exploratory Results](#exploratory-results)
- [Interpretation](#interpretation)
- [Limitations](#limitations)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Data Collection and Processing](#data-collection-and-processing)
  - [Collection Workers](#collection-workers)
  - [PostgreSQL](#postgresql-collection-state-and-job-tracking)
  - [Parquet](#parquet-match-and-timeline-datasets)
  - [DuckDB](#duckdb-querying-parquet-files)
  - [Operational Logging](#operational-logging)
  - [Running the Collection Pipeline](#running-the-collection-pipeline)
- [Reproducing the Analysis](#reproducing-the-analysis)
- [Tracked Outputs](#tracked-outputs)
- [Technical Stack](#technical-stack)
- [Final Takeaway](#final-takeaway)
- [AI Usage](#ai-usage)

---

## Project Overview

### Architecture

The project keeps collection state separate from the larger analytical datasets:

```text
Riot API
   |
   v
Python discovery and ingestion workers
   |                         |
   v                         v
PostgreSQL                Parquet files
players, matches,         matches, participants,
processing state          snapshots, events
   |                         |
   |                         v
   |                       DuckDB
   |                       SQL views and audits
   |                         |
   +-------------------------+
                             |
                             v
                 Historical research workflow
                 lifecycle reconstruction,
                 feature engineering and matching
                             |
                             v
                 Deterministic results and
                 bounded AI-guided exploration
```

PostgreSQL tracks which players and matches the collection workers need to process. It stores identifiers and job status, not the large match and timeline datasets. Those are written to Parquet and queried with DuckDB.

The collection pipeline and the research dataset serve different purposes. A match can be successfully collected without qualifying for the historical research cohort, so new collection records are not automatically added to the analysis.

---

## Business Context and Possible Use

A possible stakeholder for this work is a **game balance or product analyst** investigating how players use a high-risk, high-reward item.

The practical question is whether Mejai's Soulstealer purchases mainly happen after a team has already built a lead, or whether purchases also appear in close and losing game states. The matched analysis compares purchase situations with non-purchase situations that had similar observed game states before the decision.

A balance analyst could use these findings to decide **where to investigate further**. For example, the close- and behind-state results may justify checking whether the pattern holds across patches, champions, player groups and other game conditions before drawing any balance conclusions. The results alone would not justify changing the item's price or strength: this is observational work, not a causal test.

This is an illustrative use case, not a commissioned project. No game studio or balance team supplied requirements, reviewed the findings or made a decision based on them.

### Results at a glance

| Team state at purchase | Matched sets | Matched win-rate difference |
| --- | ---: | ---: |
| Close | 4,999 | **+10.42 pp** |
| Behind | 2,009 | **+8.28 pp** |
| Ahead | 13,983 | **+1.21 pp** |
| **Overall** | **20,991** | **+4.08 pp** |

The result is an average difference within the matched sample. It does not mean that buying Mejai increased an individual player's chance of winning by that amount. Also, 74,911 of the 80,821 eligible matches (92.7%) were played in July 2026, so the pooled result is weighted heavily toward that month.

---

## External Feedback

I shared the project README and architecture with a senior data engineer and received informal feedback on the design. The discussion covered the separation between PostgreSQL job state and Parquet analytical data, the use of `SKIP LOCKED` and lease tokens for concurrent workers, independent match-data and timeline processing states, and the need to describe the results as associations rather than causal effects.

That feedback helped shape the engineering documentation and prompted a closer look at orchestration, failure handling and how the project communicates its purpose. The cohort-protection check and operational logging are part of the subsequent work on the pipeline.

This was an informal architecture discussion, **not a formal code review or an independent validation of the statistical analysis**. The project has primarily been developed independently, and external code review and feedback from an actual business stakeholder remain useful next steps.

---

## Dataset

### Match-level scale

| Stage | Count |
| --- | ---: |
| Matches in the current collection manifest | 80,869 |
| Eligible valid matches | 80,821 |
| Reconstructed Mejai purchase events | 34,251 |
| Reconstructed purchase lifecycles | 26,350 |
| Primary eligible Mejai purchases | 25,416 |

The collection targeted **high-MMR Ranked Solo/Duo** games from Vietnam, EU West, North America and Korea. It started with seed accounts in each region, then used players found in collected matches to discover further matches. The crawler kept checkpointed state so collection could resume without starting over.

### Match period and patch coverage

The 80,821 eligible matches in the existing research cohort were played between **5 January 2025 and 31 July 2026 (UTC)**.

The Riot Match API `game_version` values represented in the cohort are:

- `14.24.x`
- `15.6.x`, `15.8.x`, `15.10.x` to `15.12.x`, and `15.14.x` to `15.20.x`
- `15.22.x` to `15.24.x`
- `16.1.x` to `16.15.x`

These are the version prefixes returned in the match data. Since Riot moved to year-based public patch labels in 2025, the API's `15.x` and `16.x` prefixes correspond to the public `25.x` and `26.x` patch lines.

The date range crosses several Ranked periods:

- **5–6 January 2025:** four matches from the final days of the 2024 Ranked year.
- **9 January 2025 – 7 January 2026:** the 2025 Ranked year, covering Seasons 1, 2 and 3.
- **8 January – 31 July 2026:** the 2026 Ranked year, covering Seasons 1 and 2 and the first days of Season 3.

These boundaries follow Riot's regional server schedules. Match timestamps are stored in UTC, so games close to a season transition may fall on an adjacent UTC date. See Riot's [2024 Ranked year end and 2025 Season 1 start](https://support.riotgames.com/en-us/league-of-legends/gameplay/end-of-season-2024-split-3), [2025 Season 2 schedule](https://www.leagueoflegends.com/en-au/news/game-updates/patch-25-09-notes/), [2025 Season 3 schedule](https://www.leagueoflegends.com/en-sg/news/game-updates/patch-25-16-notes/), [2026 Season 1 start](https://www.leagueoflegends.com/en-us/news/game-updates/patch-26-1-notes/), and [2026 Season 3 start](https://www.leagueoflegends.com/en-gb/news/game-updates/league-of-legends-patch-26-14-notes/).

The cohort is not evenly distributed over this period: **74,911 of the 80,821 eligible matches (92.7%) were played in July 2026**. The remaining 5,910 matches are spread across January 2025 to June 2026. This is a broad multi-season collection, but it is heavily weighted toward the final month.

### Purchase lifecycle reconstruction

Mejai purchases were reconstructed from timeline events rather than inferred only from final inventories.

| Lifecycle status | Count |
| --- | ---: |
| `RETAINED` | 21,196 |
| `SOLD` | 4,220 |
| `UNDONE` | 934 |
| **Total** | **26,350** |

The primary analysis uses:

```text
RETAINED + SOLD
```

and excludes:

```text
UNDONE
```

This produces **25,416 primary eligible purchases**.

`UNDONE` purchases are excluded because an immediately reversed transaction does not represent the same purchase decision as a retained or later-sold item.

---

## Research Design

### Unit of analysis

The analysis is built around the **Mejai purchase event**, not simply the player or full match.

For each eligible purchase, the pipeline reconstructs game state around the purchase timestamp. Candidate controls are observations where a comparable player **did not purchase Mejai** at a similar point under similar conditions.

### Purchase-time information

The matching and diagnostic pipeline uses information such as:

- game time;
- player level;
- player total gold;
- player current gold;
- player XP;
- minion and jungle CS;
- player gold difference versus the same-role opponent;
- player XP difference versus the same-role opponent;
- rest-of-team gold difference;
- rest-of-team XP difference;
- whole-team gold and XP state;
- recent kills, deaths, and assists;
- prior Dark Seal ownership;
- region;
- team position; and
- champion identity for balance diagnostics.

Recent combat features use a five-minute lookback window.

### Why matching?

The central confounding problem is:

```text
Strong game state
      |
      +------> higher probability of buying Mejai
      |
      +------> higher probability of winning
```

A raw win-rate comparison would mix the purchase itself with the game conditions that may have influenced the decision to buy it.

The aim is to compare each purchase with non-purchase situations that had similar observed game states beforehand. This makes the groups more comparable, although it cannot account for factors that were not measured.

---

## Primary Matching Strategy

The primary analysis uses **variable-ratio matching, with up to three controls for each Mejai purchase case**.

### Primary restrictions

The matching process required:

- the same region;
- the same team position;
- the same prior Dark Seal status;
- a maximum current-gold gap of **750 gold**;
- game-state and recent-event variables to rank candidate controls;
- up to **3 controls per case**; and
- control weights within each matched set to sum to 1.

### Matched sample

| Metric | Primary result |
| --- | ---: |
| Eligible Mejai cases | 25,416 |
| Matched cases | 20,991 |
| Matching coverage | 82.59% |
| Selected control rows | 34,128 |
| Unique control observations | 31,647 |
| Controls reused | 2,191 |
| Maximum control reuse | 5 |
| Mean current-gold gap | 318.4 |
| Maximum current-gold gap | 750 |

All **34,128** selected primary control rows satisfied the exact prior-Dark-Seal requirement. No Dark Seal fallback controls were used in the primary analysis.

### Outcome calculation

For each matched set:

```text
matched risk difference
    = case win indicator
    - weighted control win rate
```

The overall result is the average of the matched-set differences. Each set contributes one result, so cases with more controls do not automatically carry more weight.

---

## Primary Results

### Overall matched result

The final primary analysis contains **20,991 matched Mejai purchase cases**.

| Group | Win rate |
| --- | ---: |
| Mejai purchase cases | 77.28% |
| Weighted matched controls | 73.20% |
| **Matched win-rate difference** | **+4.08 percentage points** |

Approximate 95% confidence interval for the matched-set difference:

```text
+3.43 pp to +4.72 pp
```

The matched sample shows a positive difference, but this is still an **observational association**, not evidence that the purchase caused the win.

### Team state

| Team state | Matched sets | Matched win-rate difference |
| --- | ---: | ---: |
| Close | 4,999 | **+10.42 pp** |
| Ahead | 13,983 | **+1.21 pp** |
| Behind | 2,009 | **+8.28 pp** |

The largest differences appear when the team was **close** or **behind**, rather than already ahead. This suggests the association is not limited to games where the buyer's team had a large lead. It does **not**, however, show that buying Mejai causes a comeback.

### Player state

| Player state | Matched sets | Matched win-rate difference |
| --- | ---: | ---: |
| Close | 5,830 | **+5.03 pp** |
| Ahead | 13,610 | **+3.82 pp** |
| Behind | 1,551 | **+2.75 pp** |

The matched difference is positive in all three player-state groups.

### Purchase timing

| Purchase timing | Matched sets | Matched win-rate difference |
| --- | ---: | ---: |
| Before 15 minutes | 4,364 | **+4.61 pp** |
| 15-25 minutes | 11,198 | **+4.31 pp** |
| After 25 minutes | 5,429 | **+3.17 pp** |

The positive difference also appears across all three purchase-time windows.

---

## Balance and Robustness

Matching quality was evaluated separately from the outcome analysis.

### Primary balance

| Diagnostic | Result |
| --- | ---: |
| Matched sets | 20,991 |
| Selected control rows | 34,128 |
| Control effective sample size | 28,050.5 |
| Median absolute SMD | 0.0185 |
| Maximum absolute SMD | 0.3615 |
| Covariates with \|SMD\| < 0.10 | 14 |
| Covariates with 0.10 <= \|SMD\| < 0.20 | 0 |
| Covariates with \|SMD\| >= 0.20 | 4 |

Exact within-set mismatch counts for **region**, **team position**, and **prior Dark Seal status** were all zero.

### Residual imbalance

Four numeric covariates retained larger standardized mean differences:

| Covariate | SMD |
| --- | ---: |
| Deaths in previous 5 minutes | -0.361 |
| Kills in previous 5 minutes | +0.295 |
| Player current gold | +0.260 |
| Assists in previous 5 minutes | +0.207 |

These are worth keeping in mind when interpreting the results: the matched groups are still different on some measured features.

### Sensitivity and robustness checks

| Specification | Matched cases | Coverage | Matched difference |
| --- | ---: | ---: | ---: |
| Primary variable ratio | 20,991 | 82.59% | **+4.08 pp** |
| Relaxed variable ratio | 24,939 | 98.12% | **+3.35 pp** |
| Primary 1:1 | 20,991 | 82.59% | **+4.16 pp** |

The relaxed specification increases coverage but permits Dark Seal fallback matching, so it is treated as a sensitivity analysis rather than the primary design.

The 1:1 robustness result is close to the primary variable-ratio estimate.

---

## AI-Assisted Exploratory Analysis

I completed the primary analysis before running the exploratory AI step. The local model is used only to choose from a short list of follow-up analyses; it does not calculate the statistics or change the primary results.

### Local model

The project uses:

```text
Ollama
qwen3:4b-instruct
```

### Allowed analyses

The model can choose from three analyses:

```text
team_state × player_state
team_state × purchase_time_group
player_state × purchase_time_group
```

The maximum number of exploratory steps is:

```text
2
```

The workflow is limited to two steps. The model reviews the existing results, chooses one of the allowed subgroup analyses, and receives the result calculated by Python. It can then choose one more analysis or stop.

### Guardrails

The model cannot:

- execute arbitrary Python or SQL;
- modify the matcher;
- change the primary analysis;
- alter matching calipers;
- create unrestricted statistical procedures;
- search arbitrary subgroup combinations;
- change the minimum support threshold;
- calculate final statistics itself; or
- promote exploratory results into primary findings.

Python validates the requested action and performs all calculations.

### Architecture

```text
Frozen primary evidence
        |
        v
Local LLM chooses approved question
        |
        v
Python validates action
        |
        v
Python computes deterministic result
        |
        v
Result returned to LLM
        |
        v
LLM chooses another approved question or stops
        |
        v
Full audit trace saved
```

This keeps the model in a supporting role. The statistical results come from the Python analysis, not from model-generated calculations or explanations.

---

## Exploratory Results

These tables break the matched results down by two variables at a time. They are descriptive analyses, not formal tests of interaction or moderation.

Cells require at least **200 matched sets**.

### Step 1 — Team State x Purchase Timing

| Team state | Purchase timing | Matched sets | Matched difference |
| --- | --- | ---: | ---: |
| Close | 15-25 min | 2,330 | **+11.69 pp** |
| Close | Before 15 min | 1,417 | **+11.37 pp** |
| Behind | 15-25 min | 927 | **+9.89 pp** |
| Behind | After 25 min | 923 | **+8.63 pp** |
| Close | After 25 min | 1,252 | **+6.96 pp** |
| Ahead | Before 15 min | 2,788 | **+1.61 pp** |
| Ahead | 15-25 min | 7,941 | **+1.50 pp** |
| Ahead | After 25 min | 3,254 | **+0.15 pp** |

The behind-before-15 cell did not meet the minimum support threshold.

### Step 2 — Player State x Purchase Timing

| Player state | Purchase timing | Matched sets | Matched difference |
| --- | --- | ---: | ---: |
| Close | Before 15 min | 1,215 | **+5.54 pp** |
| Close | 15-25 min | 3,002 | **+5.21 pp** |
| Ahead | Before 15 min | 3,101 | **+4.32 pp** |
| Close | After 25 min | 1,613 | **+4.30 pp** |
| Ahead | 15-25 min | 7,507 | **+4.10 pp** |
| Behind | After 25 min | 814 | **+2.97 pp** |
| Behind | 15-25 min | 689 | **+2.71 pp** |
| Ahead | After 25 min | 3,002 | **+2.61 pp** |

The behind-before-15 cell did not meet the minimum support threshold.

Cell-level confidence intervals do **not** establish statistically significant differences between cells.

---

## Interpretation

The primary results suggest that the association between Mejai purchases and winning is not limited to games where the buyer's team was already far ahead.

Overall:

```text
Matched difference: +4.08 pp
```

By team state:

```text
Close:  +10.42 pp
Behind:  +8.28 pp
Ahead:   +1.21 pp
```

The exploratory tables show a similar pattern in several close and behind team-state groups, across different purchase-time windows. These comparisons are descriptive and should be interpreted cautiously.

Taken together, the results suggest that:

> **Mejai purchases are positively associated with winning within the final matched sample, including in close and behind game-state strata.**

The project does **not** establish:

> Buying Mejai causes a higher probability of winning.

Other factors may still affect both the decision to buy Mejai and the match outcome. These could include player skill, champion and team composition, recall timing, or information about the game that is not captured in the dataset.

### Lifecycle outcomes

Lifecycle was also retained for descriptive post-purchase analysis:

| Lifecycle | Matched sets | Matched difference |
| --- | ---: | ---: |
| Retained | 17,507 | +8.34 pp |
| Sold | 3,484 | -17.36 pp |

These results are **descriptive only**. Whether Mejai is eventually retained or sold is determined after the original purchase and may depend on how the match develops, so lifecycle status is not treated as a purchase-time causal grouping.

---

## Limitations

### Observational design

Matching improves comparability on observed variables but cannot eliminate unmeasured confounding.

### Residual imbalance

Several recent-combat and gold variables remain meaningfully imbalanced after matching.

### Purchase selection

Mejai is not purchased randomly. The purchase may depend on player skill, champion identity, team composition, perceived risk, recall timing, or other unmeasured information.

### Matching coverage

The strict primary design matches **82.59%** of eligible cases. Unmatched cases may differ systematically from matched cases.

### High-MMR collection strategy

The collection began from seed accounts selected for high MMR and expanded through players found in their matches. The match records do not include each player's rank at the time of every game, so the rank of every included match cannot be independently verified. The results should not be read as a fully rank-verified high-MMR sample. They may also not apply in the same way to lower ranks, other queues, coordinated teams, or professional play.

### Time period and patch coverage

The cohort pools matches across the end of the 2024 Ranked year, all three seasons of the 2025 Ranked year, and the first part of the 2026 Ranked year. It includes API `game_version` prefixes from `14.24` through `16.15`, with gaps in the represented 2025 patch versions.

The study pools this period to examine purchase decisions in comparable pre-purchase game states. That assumes the broad purchase context is comparable enough to analyse together. The study does not separately test whether Mejai's balance, champion balance, map or game systems, or player behaviour changed meaningfully between patches and seasons. The pooled findings should therefore not be treated as evidence that the association was the same in every patch or season.

The sample is also heavily concentrated in July 2026: 74,911 of 80,821 eligible matches (92.7%) were played in that month. The headline result is consequently driven mainly by matches from that period, not by an even contribution from every season.

### Exploratory subgroup selection

The model selected the subgroup analyses after the primary results were available. These follow-ups are exploratory; they were not specified in advance as confirmatory tests.

### No formal interaction test

The subgroup tables compare descriptive results across combinations of variables. They do not test whether the differences between groups are statistically significant, and they should not be read as evidence of an interaction effect.

### Lifecycle is post-purchase

`RETAINED` and `SOLD` describe what happened after purchase and cannot be interpreted as if lifecycle status were assigned at purchase time.

---

## Repository Structure

The main parts of the repository are organised as follows:

```text
mejai-ai/
|
|-- main.py
|   Earlier batch-processing entry point retained from the original
|   collection workflow.
|
|-- requirements.txt
|
|-- sql/
|   |-- postgres/
|   |   Schema, migrations and database queue tests.
|   |
|   `-- duckdb/
|       SQL audits and analyses over Parquet and generated research files.
|
|-- src/
|   |-- api/
|   |   Riot API client, discovery worker, match-data worker,
|   |   timeline worker and worker recovery tests.
|   |
|   |-- database/
|   |   PostgreSQL connection, player and match queues,
|   |   and pipeline status queries.
|   |
|   |-- extractors/
|   |   Match, snapshot and event extraction.
|   |
|   |-- analysis/
|   |   Mejai event reconstruction and DuckDB query utilities.
|   |
|   |-- prepare/
|   |   Valid-match manifest generation.
|   |
|   |-- validation/
|   |   Parquet validation and event-schema repair utilities.
|   |
|   |-- research/
|   |   Feature engineering, matched analysis, validation
|   |   and the bounded local-LLM analyst.
|   |
|   |-- logging_config.py
|   |   Console and rotating file logging for the collection pipeline.
|   |
|   |-- parquet_writer.py
|   |-- process_match.py
|   `-- run_pipeline.py
|
|-- reports/
|   |-- primary/
|   `-- exploratory/
|
`-- tests/
    Region-routing tests.
```

There are also tests alongside the database code, API workers, Parquet writer and validation modules.

---

## Installation

### 1. Clone the repository

```powershell
git clone <repository-url>
cd mejai-ai
```

### 2. Create and activate a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```powershell
pip install -r requirements.txt
```

The requirements file lists the Python packages used by the project, including Pandas, NumPy, PyArrow, DuckDB, Psycopg and the Ollama client.

### 4. Configure local services

Create a local `.env` file in the project root. The collection code uses a Riot API key, and the PostgreSQL client reads the following connection settings:

```text
RIOT_API_KEY=your_riot_api_key_here

POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=mejai_research
POSTGRES_USER=your_database_user
POSTGRES_PASSWORD=your_database_password
```

The database name and credentials should match a PostgreSQL database you have created locally. `POSTGRES_DB`, `POSTGRES_USER` and `POSTGRES_PASSWORD` are required by the connection code; host and port default to `localhost` and `5432`.

Keep `.env` local. It is ignored by Git and should not be committed.

### 5. PostgreSQL schema

The SQL files under `sql/postgres/` contain the schema, subsequent schema changes and database tests. The current implementation uses the player-region model and separate match-processing states described below.

These SQL files serve different purposes: some change the schema, while others test it. For example, `05_player_regions_migration.sql` replaces the earlier player table and stops if that table already contains records. It should not be run again against an existing populated database. The files ending in `_test.sql`, along with the schema smoke test, are tests rather than setup scripts.

### 6. Configure the local AI analyst

The configured Ollama model is:

```text
qwen3:4b-instruct
```

After installing Ollama:

```powershell
ollama pull qwen3:4b-instruct
```

The Python client expects Ollama at:

```text
http://localhost:11434
```

---

## Data Collection and Processing

The full raw and generated dataset is intentionally **not tracked in Git**.

Generated data lives under:

```text
data/
```

Crawler checkpoints live under:

```text
checkpoints/
```

Neither folder is tracked in Git. The collected data is large, and the full crawl is not included in the repository. To rerun the research steps, the required local datasets and intermediate files need to be available under `data/`.

### Collection workers

The current queue-managed pipeline is run through `src.run_pipeline`. It has three processing stages:

1. **Player discovery** — retrieves match IDs for queued player-region records.
2. **Match data** — retrieves match metadata and participant information.
3. **Timeline** — retrieves timeline frames and events.

Each stage has its own worker under `src/api/`. Jobs are processed in batches, and their status is stored in PostgreSQL so a later run can pick up work that is still pending or eligible for retry.

### PostgreSQL: collection state and job tracking

PostgreSQL is the operational store for the collection pipeline. It holds identifiers and processing metadata, rather than the large match and timeline payloads.

The main tables have distinct responsibilities:

| Table | What it tracks |
| --- | --- |
| `players` | Globally unique player PUUIDs. |
| `player_regions` | A player's discovery status for each Riot routing region. |
| `matches` | Discovered match IDs and their routing region. |
| `match_processing` | Separate processing states for match data and timeline data. |

The queue functions in `src/database/queue.py` and `src/database/match_queue.py` handle claiming jobs, marking them complete, recording failures and renewing leases. For each job, PostgreSQL stores the attempt count, next retry time, last error and lease details.

The main safeguards are:

- Primary keys and conflict handling prevent duplicate player, player-region and match records.
- Match-data and timeline jobs have independent statuses, so completing one stage does not automatically mark the other as complete.
- Workers use PostgreSQL's `SKIP LOCKED` row locking when claiming jobs, so concurrent workers can take different jobs without claiming the same one.
- Each lease has an expiry time and a unique token. A worker needs the current token to update the job, which prevents an old worker from changing the status after another worker has reclaimed it.
- Failed jobs can be retried after a delay, up to the configured attempt limit.

The pipeline status command reports the queue counts for a routing region:

```powershell
py -m src.run_pipeline --region sea --status
```

This reports the state of the collection queue. It does not tell you how many matches are eligible for the historical research sample.

### Parquet: match and timeline datasets

The larger extracted datasets are written as Parquet files using PyArrow. They are separated into four folders:

| Folder | Contents |
| --- | --- |
| `matches/` | Match-level metadata. |
| `participants/` | Participant-level match statistics. |
| `snapshots/` | Player game-state snapshots at timeline frames. |
| `events/` | Timeline events such as purchases, kills and objectives. |

This leaves PostgreSQL to manage collection state and keeps the larger analytical tables in a format that can be read efficiently by the analysis code.

### DuckDB: querying Parquet files

I use DuckDB for SQL queries over the Parquet datasets. It has a different job from PostgreSQL: DuckDB is for analysis and audits, while PostgreSQL tracks collection jobs.

The connection setup is in `src/analysis/duckdb_client.py`. When the project opens a DuckDB connection, it creates views for the four Parquet datasets:

```text
matches
participants
snapshots
events
```

Each view reads all Parquet files in its folder with `read_parquet()`. I use `union_by_name = true` to handle files where the same columns appear in a different order.

To run one of the SQL files, I use `src/analysis/run_sql.py` from the project root. For example:

```powershell
py -m src.analysis.run_sql sql/duckdb/01_mejai_event_audit.sql
```

The SQL files in `sql/duckdb/` are used for tasks such as:

- auditing Mejai purchase, sale and undo events;
- reconciling raw purchase events with reconstructed lifecycles;
- summarising lifecycle status and purchase timing;
- examining repeat purchases; and
- checking checkpoint coverage and match-processing outputs.

A few of these queries also read generated manifests, JSON files or checkpoint CSVs. Those files need to be present at the paths used in the query.

### Operational Logging

The collection pipeline uses Python's built-in logging module for operational messages from the runner, workers and Riot API client.

Logs are written to the console and to:

```text
data/logs/pipeline.log
```

The file handler rotates at 5 MB and keeps up to three backup files. The `data/` directory is excluded from Git, so local logs and generated data are not committed to the repository.

The logs record worker starts and summaries, completed jobs and batches, retryable API errors, rate limits, failures and lease-loss situations. PostgreSQL remains the source of truth for job status, attempts and retry scheduling; the log is an operational record that helps explain what happened during a run. Some lower-level data-writing and validation messages still use console output.

### Running the collection pipeline

The command-line interface lets me run a limited number of jobs for one region at a time. For example:

```powershell
# Discover match IDs for up to 10 queued player-region jobs.
py -m src.run_pipeline --region sea --discover 10 --status

# Process up to 20 match-data jobs and 20 timeline jobs.
py -m src.run_pipeline --region sea --match-data 20 --timeline 20 --status --validate

# Check queue status without processing new jobs.
py -m src.run_pipeline --region sea --status
```

The validation options can check the latest batch, one specific batch, or a range of batches. By default, `--validate` checks only the latest available batch for each stage. It does not recheck every Parquet file in the dataset.

For each account, discovery requests the most recent eligible matches available at the time of the API call. This helps find new matches, but it does not reproduce an earlier crawl exactly. The research manifest separately enforces the fixed UTC window from 1 January 2025 (inclusive) to 1 August 2026 (exclusive), in addition to the queue, completion, participant and timeline checks. Matches collected outside that window remain available to the collection pipeline but are marked ineligible for this study.

---

## Reproducing the Analysis

The research steps are run separately, using intermediate files saved under `data/`. The main run order is:

### 1. Valid-match manifest

```powershell
py -m src.prepare.build_valid_match_manifest
```

The builder applies the fixed UTC cohort window and compares the proposed eligible match IDs with the existing manifest before writing. Keep `data/validation/valid_match_manifest.parquet` in place when rebuilding: it acts as the baseline. If the eligible IDs differ, the builder stops and leaves the current manifest unchanged.

### 2. Mejai event catalogue

```powershell
py -m src.analysis.mejai_events
```

### 3. Purchase lifecycle reconstruction

```powershell
py -m src.analysis.reconstruct_mejai_events
```

### 4. Purchase-case research dataset

```powershell
py -m src.research.build_research_dataset
```

### 5. Generalized non-purchase candidate pool

```powershell
py -m src.research.build_purchase_comparison
```

### 6. Purchase-decision event features

```powershell
py -m src.research.build_purchase_decision_features
```

### 7. Matched analysis datasets

```powershell
py -m src.research.build_matched_analysis_dataset
```

### 8. Research validation

```powershell
py -m src.research.validate_dataset
py -m src.research.validate_semantics
py -m src.research.validate_matching_balance
```

### 9. Deterministic outcome evidence

```powershell
py -m src.research.AI.generate_report --evidence-only
```

### 10. Bounded AI-guided exploration

Requires Ollama and `qwen3:4b-instruct`:

```powershell
py -m src.research.AI.analyst
```

The AI stage is **post-primary exploratory analysis**.

---

## Tracked Outputs

Large generated datasets remain local. The repository tracks a compact evidence package instead.

### `reports/primary/`

#### `matching_summary.csv`

Summary of primary variable-ratio, relaxed sensitivity, and 1:1 robustness matching.

#### `matching_balance_report.txt`

Detailed final matching-balance diagnostics.

#### `outcome_summary.csv`

Overall deterministic matched outcome result.

#### `outcome_by_group.csv`

Deterministic subgroup summaries by team state, player state, purchase timing, and descriptive lifecycle status.

### Local AI audit trace

The bounded AI analyst writes `analyst_trace.json` and its exploratory memo under `data/analysis/generalized_outcome/ai_exploration/` during local runs. These generated files are not tracked by Git. The trace records the model's choices and reasons alongside the deterministic results calculated by Python.

### `reports/exploratory/`

#### `step_1_team_state_by_purchase_time_group.csv`

Deterministic output for the first AI-selected joint subgroup analysis.

#### `step_2_player_state_by_purchase_time_group.csv`

Deterministic output for the second AI-selected joint subgroup analysis.

The CSV files contain the results used for interpretation. The model's free-form explanations are not treated as statistical evidence.

---

## Technical Stack

### Data collection

- Python
- Riot Games API
- Requests
- Python-dotenv
- Checkpointed, multi-region collection

### Data engineering and storage

- PostgreSQL and Psycopg for player, match and processing metadata
- PyArrow and Parquet for match, participant, snapshot and event datasets
- DuckDB for SQL queries over Parquet and generated research outputs
- Retry handling, job leases, duplicate prevention and processing-state tracking
- Python logging with console output and rotating local log files

### Statistical analysis

- Pandas and NumPy
- Observational matched comparisons
- Variable-ratio matching
- Weighted within-set controls
- Standardized mean difference diagnostics
- Sensitivity and robustness specifications
- Deterministic subgroup analysis

### AI integration

- Ollama
- Qwen3 4B Instruct
- Restricted JSON action protocol
- Deterministic Python execution
- Bounded two-step exploratory loop
- Auditable trace output

The collection stages are currently run through the Python command-line interface. A scheduler or cloud orchestration service is not part of the current implementation.

---

## Final Takeaway

The final matched study finds a positive association between Mejai's Soulstealer purchases and winning:

```text
Overall matched difference: +4.08 percentage points
```

The association is not concentrated only in already-ahead team states:

```text
Close team state:  +10.42 pp
Behind team state:  +8.28 pp
Ahead team state:   +1.21 pp
```

The matched results are not limited to games where the buyer's team was already far ahead. The largest differences appear in close and behind team states. This gives a more qualified picture than simply saying that Mejai performs well because players buy it when they are winning.

The exploratory analysis looked at combinations of game state and purchase timing. Several close and behind-state groups showed a similar pattern, but these follow-up results remain descriptive and did not change the primary analysis.

The conclusion remains observational: matching improves comparability between purchase and non-purchase situations, but residual imbalance and unmeasured factors remain. The project therefore supports an association between Mejai purchases and higher win rates across multiple game states, rather than a causal claim that purchasing Mejai itself increases the probability of winning.

## AI Usage

I used AI tools during development for code review, debugging, documentation and research discussion. I reviewed the implementation and validation results, and made the final decisions about the research methods and how to interpret the findings.

The local model used for the exploratory analysis is a separate part of the research workflow, described above.
