import argparse
from pathlib import Path

from src.analysis.duckdb_client import (
    get_connection,
    create_parquet_views,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(
        description="Execute a SQL file using DuckDB."
    )
    parser.add_argument("sql_file", type=Path)
    args = parser.parse_args()

    sql_path = args.sql_file
    if not sql_path.is_absolute():
        sql_path = PROJECT_ROOT / sql_path

    if not sql_path.is_file():
        parser.error(f"SQL file not found: {sql_path}")

    con = get_connection()

    try:
        create_parquet_views(con)

        sql = sql_path.read_text(encoding="utf-8")
        result = con.execute(sql).fetchdf()

        print(result.to_string(index=False))

    finally:
        con.close()


if __name__ == "__main__":
    main()