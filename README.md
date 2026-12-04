# Analysing High-Risk, High-Reward Game Decisions Using Matched Game States

An observational League of Legends data project examining whether **Mejai's Soulstealer** is mainly associated with already-winning game states, or whether positive matched win-rate differences also appear when the buyer's team is losing.

The repository brings together the original research workflow and the data pipeline behind it: Riot API collection, timeline extraction, Parquet storage, PostgreSQL-based collection tracking, DuckDB queries, purchase-lifecycle reconstruction, feature engineering, matched observational analysis, and validation. A constrained local LLM is used for a small number of exploratory follow-up questions; Python validates each action and performs the calculations.

The research cohort is defined by the project's historical match-selection criteria. Matches collected during later pipeline tests are not automatically part of the primary analysis just because they are present in the collection store.

> **Important:** this is an observational study. Reported differences are associations within matched comparisons and should not be interpreted as causal effects of purchasing Mejai's Soulstealer.

---

## Contents

- [Project Overview](#project-overview)
- [Data Engineering: PostgreSQL, Parquet and DuckDB](#data-engineering-postgresql-parquet-and-duckdb)
- [Running the Collection Pipeline](#running-the-collection-pipeline)
- [Querying Parquet with DuckDB](#querying-parquet-with-duckdb)
- [Dataset](#dataset)
- [Research Design](#research-design)
- [Primary Matching Strategy](#primary-matching-strategy)
- [Primary Results](#primary-results)
- [Balance and Robustness](#balance-and-robustness)
- [AI-Native Exploratory Analysis](#ai-native-exploratory-analysis)
- [Exploratory Results](#exploratory-results)
- [Interpretation](#interpretation)
- [Limitations](#limitations)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Data Collection and Processing](#data-collection-and-processing)
- [Reproducing the Analysis](#reproducing-the-analysis)
- [Tracked Outputs](#tracked-outputs)
- [Tech Stack](#technical-stack)
- [Takeaway](#final-takeaway)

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

PostgreSQL is used to keep track of what the collection workers need to process. It does not store the large timeline event tables. Those remain in Parquet, which DuckDB can query directly.

### Design principles

The implementation is split into a few responsibilities:

1. **Collection** — Python workers use the Riot API to discover match IDs and retrieve match and timeline data.
2. **Operational state** — PostgreSQL tracks players, player-region discovery jobs, match IDs, processing status, attempts and leases.
3. **Analytical storage** — PyArrow writes the larger match, participant, snapshot and event datasets to Parquet. DuckDB queries those files without loading the event data into PostgreSQL.
4. **Research** — deterministic Python and SQL steps reconstruct purchase lifecycles, build features, create matched samples and validate the results.
5. **Exploration** — a constrained local model can select from a small set of approved follow-up analyses after the primary analysis is complete.

The collection system and the research cohort are related, but they are not interchangeable. A newly collected match still has to meet the research eligibility criteria before it can contribute to the primary results.

---

## Dataset

### Match-level scale

| Stage | Count |
| --- | ---: |
| Total collected matches | 80,824 |
| Eligible valid matches | 80,821 |
| Reconstructed Mejai purchase events | 34,251 |
| Reconstructed purchase lifecycles | 26,350 |
| Primary eligible Mejai purchases | 25,416 |

The collection strategy targeted **high-MMR Ranked Solo/Duo** games across multiple Riot servers: Vietnam, EU West, North America, Korea. Match discovery began from regional seed accounts and expanded through participant relationships with checkpointed collection state.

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

A raw win-rate comparison would therefore mix the purchase with the conditions that made the purchase more likely.

Matching attempts to construct a more comparable non-purchase reference group on observed pre-purchase state. This reduces, but does not eliminate, confounding.

---

## Primary Matching Strategy

The frozen primary design uses **variable-ratio matching with up to three controls per Mejai case**.

### Primary restrictions

The final primary matcher includes:

- same region;
- same team position;
- exact prior Dark Seal status;
- a hard maximum current-gold gap of **750 gold**;
- state and recent-event variables used for candidate ranking;
- up to **3 controls per case**; and
- within-set control weights that sum to 1.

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

The overall reported difference is the mean matched-set difference. This preserves the variable-ratio weighting design instead of allowing cases with more controls to dominate the estimate.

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

The result is positive in the final matched sample, but remains an **observational association**.

### Team state

| Team state | Matched sets | Matched win-rate difference |
| --- | ---: | ---: |
| Close | 4,999 | **+10.42 pp** |
| Ahead | 13,983 | **+1.21 pp** |
| Behind | 2,009 | **+8.28 pp** |

The largest descriptive matched differences appear in **close** and **behind** team states rather than in the already-ahead group. What this means is that it argues against interpreting the entire observed Mejai association as a simple "already winning by a lot" pattern; it does **not** show that buying Mejai causes a comeback.

### Player state

| Player state | Matched sets | Matched win-rate difference |
| --- | ---: | ---: |
| Close | 5,830 | **+5.03 pp** |
| Ahead | 13,610 | **+3.82 pp** |
| Behind | 1,551 | **+2.75 pp** |

The matched difference remains positive across all three player-state groups.

### Purchase timing

| Purchase timing | Matched sets | Matched win-rate difference |
| --- | ---: | ---: |
| Before 15 minutes | 4,364 | **+4.61 pp** |
| 15-25 minutes | 11,198 | **+4.31 pp** |
| After 25 minutes | 5,429 | **+3.17 pp** |

The positive matched association is not isolated to a single purchase-time window.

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

These residual imbalances are important limitations. The matched groups are not perfectly balanced on every measured feature.

### Sensitivity and robustness checks

| Specification | Matched cases | Coverage | Matched difference |
| --- | ---: | ---: | ---: |
| Primary variable ratio | 20,991 | 82.59% | **+4.08 pp** |
| Relaxed variable ratio | 24,939 | 98.12% | **+3.35 pp** |
| Primary 1:1 | 20,991 | 82.59% | **+4.16 pp** |

The relaxed specification increases coverage but permits Dark Seal fallback matching, so it is treated as a sensitivity analysis rather than the primary design.

The 1:1 robustness result is close to the primary variable-ratio estimate.

---

## AI-Native Exploratory Analysis

The primary statistical analysis was completed and frozen **before** the AI-guided exploration.

The AI component is deliberately constrained so that the model can direct a small exploratory workflow without becoming the statistical engine.

### Local model

The project uses:

```text
Ollama
qwen3:4b-instruct
```

### Allowed analyses

The model may choose only from:

```text
team_state × player_state
team_state × purchase_time_group
player_state × purchase_time_group
```

The maximum number of exploratory steps is:

```text
2
```

The model can:

1. inspect deterministic primary evidence;
2. choose one approved joint subgroup analysis;
3. receive the deterministic Python result; and
4. choose one additional approved analysis or stop.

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

This makes the project AI-native without allowing model-generated prose or calculations to replace the statistical pipeline.

---

## Exploratory Results

These results are **descriptive joint subgroup analyses**, not formal interaction or moderation tests.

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

The primary matched analysis does not support a purely simplistic interpretation of Mejai's Soulstealer as an item whose observed success is explained only by players purchasing it while already far ahead.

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

The exploratory joint subgroup analysis adds nuance by showing that several larger descriptive differences also occur in close or behind team states across different purchase windows.

The appropriate conclusion is:

> **Mejai purchases are positively associated with winning within the final matched sample, including in close and behind game-state strata.**

The project does **not** establish:

> Buying Mejai causes a higher probability of winning.

Unobserved player quality, champion-specific context, team composition, recall timing, decision context, and other factors may still influence both the purchase and final outcome.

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

The collection strategy targeted high-MMR Ranked Solo/Duo games, as players are likely to have more accurate itemization and decision-making. Results may not generalize directly to lower ranks, other queues, coordinated teams, or professional competition.

### Exploratory subgroup selection

The AI-guided subgroup analyses were selected after the primary results were available. They are exploratory rather than independently pre-specified confirmatory analyses.

### No formal interaction test

The joint subgroup tables are descriptive cross-stratified analyses. The project does not claim formal statistical interaction, moderation, or significant differences between subgroup cells.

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

The repository also contains focused tests alongside the database, API workers, Parquet writer and validation code.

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

The requirements include the libraries used by the collection and analysis code, including Pandas, NumPy, PyArrow, DuckDB, Psycopg and the Ollama client.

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

The numbered SQL files include both migrations and tests, so they should not all be treated as setup scripts. In particular, `05_player_regions_migration.sql` replaces the earlier player table and deliberately stops if that table already contains records. Do not replay migrations against an existing populated database. The files ending in `_test.sql` and the schema smoke test are for checking behaviour, not for creating the production schema.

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

Both are ignored by version control. The historical collection is large, and reproducing the complete acquisition process is not required just to review or reproduce the research analysis.

### Collection workers

The current queue-managed pipeline is run through `src.run_pipeline`. It has three processing stages:

1. **Player discovery** — retrieves match IDs for queued player-region records.
2. **Match data** — retrieves match metadata and participant information.
3. **Timeline** — retrieves timeline frames and events.

The workers are separate Python modules under `src/api/`. They can be run independently in bounded batches, which makes it possible to resume collection without starting the entire process again.

### PostgreSQL: collection state and job tracking

PostgreSQL is the operational store for the collection pipeline. It holds identifiers and processing metadata, rather than the large match and timeline payloads.

The main tables have distinct responsibilities:

| Table | What it tracks |
| --- | --- |
| `players` | Globally unique player PUUIDs. |
| `player_regions` | A player's discovery status for each Riot routing region. |
| `matches` | Discovered match IDs and their routing region. |
| `match_processing` | Separate processing states for match data and timeline data. |

The queue code in `src/database/queue.py` and `src/database/match_queue.py` handles job claiming, completion, failure and lease renewal. A job records its attempt count, next eligible retry time, last error and lease information.

A few details are worth calling out:

- Primary keys and conflict handling prevent the same player, player-region pair or match ID from being registered repeatedly.
- Match-data and timeline jobs have independent statuses, so completing one stage does not automatically mark the other as complete.
- Workers claim jobs using PostgreSQL row locking with `SKIP LOCKED`, allowing multiple workers to claim different jobs without selecting the same pending record.
- Leases have expiry times and unique tokens. A worker must still hold the valid token to complete or fail a job, which helps prevent an older worker from overwriting the state of a job that has been reclaimed.
- Failed jobs can be returned to the queue for another attempt, subject to the retry limit and delay.

The pipeline status command reports the queue counts for a routing region:

```powershell
py -m src.run_pipeline --region sea --status
```

The status output is a view of job progress. It is not a measure of how many matches belong to the historical research sample.

### Parquet: match and timeline datasets

The larger extracted datasets are written as Parquet files using PyArrow. They are separated into four folders:

| Folder | Contents |
| --- | --- |
| `matches/` | Match-level metadata. |
| `participants/` | Participant-level match statistics. |
| `snapshots/` | Player game-state snapshots at timeline frames. |
| `events/` | Timeline events such as purchases, kills and objectives. |

This keeps the larger analytical data outside PostgreSQL while retaining a consistent columnar format for downstream processing.

### DuckDB: querying Parquet files

DuckDB provides a SQL layer over the Parquet datasets. It is separate from PostgreSQL and is used for analytical queries and audits, not for managing ingestion jobs.

The connection and view setup live in `src/analysis/duckdb_client.py`. When a DuckDB connection is opened, the code creates views named:

```text
matches
participants
snapshots
events
```

Each view reads the corresponding Parquet folder using `read_parquet()`. The views use `union_by_name = true` so files with the same logical dataset can be read even when columns are encountered in a different order.

The SQL runner in `src/analysis/run_sql.py` executes a query file from the project root. For example:

```powershell
py -m src.analysis.run_sql sql/duckdb/01_mejai_event_audit.sql
```

The scripts under `sql/duckdb/` cover several tasks, including:

- auditing Mejai purchase, sale and undo events;
- reconciling raw purchase events with reconstructed lifecycles;
- summarising lifecycle status and purchase timing;
- examining repeat purchases; and
- checking checkpoint coverage and match-processing outputs.

Some audit queries also read generated manifests, JSON files or checkpoint CSVs directly. Those inputs need to exist at the paths referenced in the SQL file before that query can run.

### Running the collection pipeline

The CLI supports bounded work by region. For example:

```powershell
# Discover match IDs for up to 10 queued player-region jobs.
py -m src.run_pipeline --region sea --discover 10 --status

# Process up to 20 match-data jobs and 20 timeline jobs.
py -m src.run_pipeline --region sea --match-data 20 --timeline 20 --status --validate

# Check queue status without processing new jobs.
py -m src.run_pipeline --region sea --status
```

The validation options can validate the latest available batches, a specific batch, or a batch-number range. The default `--validate` mode checks the latest available batch for each stage; it does not mean that every historical Parquet file has been revalidated.

Discovery requests the most recent eligible matches available for each account when the request is made. It is an incremental collection mechanism, not a way to recreate an earlier historical crawl exactly. New matches still need to meet the research selection criteria before they can be included in the primary analysis.

---

## Reproducing the Analysis

The analysis pipeline is modular. Generated intermediate datasets are expected under `data/`.

A representative active run order is:

### 1. Valid-match manifest

```powershell
py -m src.prepare.build_valid_match_manifest
```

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

### `reports/exploratory/`

#### `analyst_trace.json`

Audit trail of the bounded AI-guided exploratory path.

#### `step_1_team_state_by_purchase_time_group.csv`

Deterministic output for the first AI-selected joint subgroup analysis.

#### `step_2_player_state_by_purchase_time_group.csv`

Deterministic output for the second AI-selected joint subgroup analysis.

The deterministic CSV outputs are the authoritative exploratory evidence. Free-form model prose is not treated as statistical evidence.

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

Airflow is not currently part of the implementation. It remains a possible future orchestration layer rather than a tool used by the current pipeline.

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

These results suggest that Mejai's observed success is not explained solely by players purchasing it from already-dominant positions. In the matched sample, the largest descriptive win-rate differences instead appeared in close and behind team states, supporting a more nuanced interpretation than "Mejai only looks good because it is bought while already winning."

The bounded AI-guided exploratory analysis added further context by selecting cross-stratified follow-up analyses across game state and purchase timing. Those deterministic results showed similar patterns across several close and behind-state subgroups, while keeping the primary matched analysis unchanged.

The conclusion remains observational: matching improves comparability between purchase and non-purchase situations, but residual imbalance and unmeasured factors remain. The project therefore supports an association between Mejai purchases and higher win rates across multiple game states, rather than a causal claim that purchasing Mejai itself increases the probability of winning.

## AI Usage

AI tools were used during development for code review, debugging, documentation support, and research discussion. Final methodological decisions, implementation, validation, and interpretation were reviewed and controlled by the author.

The project's local-LLM analyst is a separate, intentional component of the research workflow and is described in the AI-Native Exploratory Analysis section above.
