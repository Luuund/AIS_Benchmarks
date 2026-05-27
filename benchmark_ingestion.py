# benchmark_ingestion.py
"""
Benchmark CSV vs Parquet ingestion into DuckDB.

Usage:
    python benchmark_ingestion.py path/to/file.csv

Runs the following steps and times each:
    1. Filter raw CSV with Polars and write a filtered CSV
    2. Ingest the filtered CSV directly into a fresh DuckDB database
    3. Filter raw CSV with Polars and write Parquet (matches the project's pipeline)
    4. Ingest the filtered Parquet into a fresh DuckDB database

Both databases are written from the same filtered data, so the ingestion
times are directly comparable. The two databases are written to separate
files (no warm caches from a shared DB, no append cost from existing data).
"""

import sys
import time
from pathlib import Path
import duckdb
import polars as pl


BATCH_SIZE = 500_000


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def filter_csv_with_polars(csv_path: Path, output_path: Path, output_format: str) -> tuple[float, int]:
    """
    Filter CSV using Polars and write to either CSV or Parquet.
    Matches the project's process_csv() function: batched read, filters on
    fishing vessels and valid coordinates.
    Returns (elapsed seconds, filtered row count).
    """
    if output_path.exists():
        output_path.unlink()

    start = time.perf_counter()

    reader = pl.read_csv_batched(csv_path, batch_size=BATCH_SIZE, infer_schema_length=10000)
    new_batches = []
    total_rows = 0

    while True:
        batches = reader.next_batches(1)
        if not batches:
            break
        batch = batches[0]

        filtered = (
            batch
            .filter(pl.col("Ship type") == "Fishing")
            .filter(pl.col("Latitude").abs() > 0.1)
            .filter(pl.col("Longitude").abs() > 0.1)
        )

        if len(filtered) == 0:
            continue

        new_batches.append(filtered)
        total_rows += len(filtered)

    if new_batches:
        combined = pl.concat(new_batches)
        if output_format == "csv":
            combined.write_csv(output_path)
        elif output_format == "parquet":
            combined.write_parquet(output_path, compression="zstd")
        else:
            raise ValueError(f"Unknown format: {output_format}")

    elapsed = time.perf_counter() - start
    return elapsed, total_rows


def ingest_csv(csv_path: Path, db_path: Path) -> float:
    """Ingest CSV into a fresh DuckDB database. Returns elapsed seconds."""
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        start = time.perf_counter()
        con.execute(f"""
            CREATE TABLE fishing_vessels AS
            SELECT * FROM read_csv_auto('{csv_path.as_posix()}')
        """)
        elapsed = time.perf_counter() - start
        row_count = con.execute("SELECT COUNT(*) FROM fishing_vessels").fetchone()[0]
        print(f"  rows ingested: {row_count:,}")
        return elapsed
    finally:
        con.close()


def ingest_parquet(parquet_path: Path, db_path: Path) -> float:
    """Ingest Parquet into a fresh DuckDB database. Returns elapsed seconds."""
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        start = time.perf_counter()
        con.execute(f"""
            CREATE TABLE fishing_vessels AS
            SELECT * FROM read_parquet('{parquet_path.as_posix()}')
        """)
        elapsed = time.perf_counter() - start
        row_count = con.execute("SELECT COUNT(*) FROM fishing_vessels").fetchone()[0]
        print(f"  rows ingested: {row_count:,}")
        return elapsed
    finally:
        con.close()


def main(csv_path: Path):
    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        sys.exit(1)

    work_dir = Path("benchmark_output")
    work_dir.mkdir(exist_ok=True)

    filtered_csv_path = work_dir / "filtered.csv"
    parquet_path = work_dir / "data.parquet"
    db_csv_path = work_dir / "from_csv.duckdb"
    db_parquet_path = work_dir / "from_parquet.duckdb"

    print(f"Input file: {csv_path}")
    print(f"  size: {file_size_mb(csv_path):.1f} MB")
    print()

    # ---- Step 1: filter CSV with Polars, write filtered CSV ----
    print("=" * 60)
    print("Step 1: Filter CSV with Polars and write filtered CSV")
    print("=" * 60)
    csv_filter_time, csv_filtered_rows = filter_csv_with_polars(
        csv_path, filtered_csv_path, output_format="csv"
    )
    print(f"  elapsed: {csv_filter_time:.2f} s")
    print(f"  filtered rows written: {csv_filtered_rows:,}")
    print(f"  filtered CSV size: {file_size_mb(filtered_csv_path):.1f} MB")
    print()

    # ---- Step 2: ingest filtered CSV into DuckDB ----
    print("=" * 60)
    print("Step 2: Ingest filtered CSV into DuckDB")
    print("=" * 60)
    csv_ingest_time = ingest_csv(filtered_csv_path, db_csv_path)
    print(f"  elapsed: {csv_ingest_time:.2f} s")
    print(f"  resulting DB size: {file_size_mb(db_csv_path):.1f} MB")
    print()

    # ---- Step 3: filter CSV with Polars, write Parquet ----
    print("=" * 60)
    print("Step 3: Filter CSV with Polars and write Parquet")
    print("=" * 60)
    parquet_filter_time, parquet_filtered_rows = filter_csv_with_polars(
        csv_path, parquet_path, output_format="parquet"
    )
    print(f"  elapsed: {parquet_filter_time:.2f} s")
    print(f"  filtered rows written: {parquet_filtered_rows:,}")
    print(f"  Parquet file size: {file_size_mb(parquet_path):.1f} MB")
    print()

    # ---- Step 4: ingest filtered Parquet into DuckDB ----
    print("=" * 60)
    print("Step 4: Ingest filtered Parquet into DuckDB")
    print("=" * 60)
    parquet_ingest_time = ingest_parquet(parquet_path, db_parquet_path)
    print(f"  elapsed: {parquet_ingest_time:.2f} s")
    print(f"  resulting DB size: {file_size_mb(db_parquet_path):.1f} MB")
    print()

    # ---- Summary ----
    print("=" * 60)
    print("Summary (both pipelines ingest the same filtered data)")
    print("=" * 60)
    print(f"Filter + write CSV:         {csv_filter_time:>7.2f} s")
    print(f"Ingest filtered CSV:        {csv_ingest_time:>7.2f} s")
    print(f"Filter + write Parquet:     {parquet_filter_time:>7.2f} s")
    print(f"Ingest filtered Parquet:    {parquet_ingest_time:>7.2f} s")
    print()
    print(f"Ingestion only (CSV vs Parquet):  {csv_ingest_time / parquet_ingest_time:>5.2f}x")
    print(f"Full pipeline (CSV vs Parquet):   {(csv_filter_time + csv_ingest_time) / (parquet_filter_time + parquet_ingest_time):>5.2f}x")
    print()
    print(f"Raw CSV input:        {file_size_mb(csv_path):>7.1f} MB")
    print(f"Filtered CSV file:    {file_size_mb(filtered_csv_path):>7.1f} MB")
    print(f"Filtered Parquet:     {file_size_mb(parquet_path):>7.1f} MB")
    print(f"Parquet vs CSV size:  {file_size_mb(filtered_csv_path) / file_size_mb(parquet_path):>5.2f}x smaller")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python benchmark_ingestion.py path/to/file.csv")
        sys.exit(1)
    main(Path(sys.argv[1]))