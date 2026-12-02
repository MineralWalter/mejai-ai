from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "analytics.duckdb"


def get_connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(DB_PATH))


from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PARQUET_DIR = DATA_DIR / "parquet"
DB_PATH = DATA_DIR / "analytics.duckdb"

TABLES = ["matches", "participants", "snapshots", "events"]


def get_connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(DB_PATH))


def create_parquet_views(con):
    for table in TABLES:
        folder = PARQUET_DIR / table
        parquet_files = list(folder.glob("*.parquet"))

        if not parquet_files:
            raise FileNotFoundError(f"No Parquet files found in {folder}")

        filepath = (folder / "*.parquet").as_posix()
        filepath = filepath.replace("'", "''")

        con.execute(f"""
            CREATE OR REPLACE VIEW {table} AS
            SELECT *
            FROM read_parquet('{filepath}', union_by_name = true)
        """)
