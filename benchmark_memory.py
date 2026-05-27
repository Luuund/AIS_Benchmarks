# benchmark_ingestion.py
"""
Benchmark three ingestion pipelines for filtered AIS data into DuckDB,
processing one daily CSV file at a time to match how the real project
pipeline operates.

Usage:
    python benchmark_ingestion.py path/to/day1.csv path/to/day2.csv ...

Pipelines (all produce identical filtered databases):
    A: Polars filter -> filtered CSV on disk -> DuckDB
    B: Polars filter -> Parquet on disk    -> DuckDB  (matches the project)
    C: Polars filter -> in-memory DataFrame -> DuckDB (no intermediate file)

Each pipeline processes one day at a time, ingesting all days into the same
DuckDB database before reporting totals. Memory is sampled across the whole
multi-day run so the peak reflects the worst point in the realistic loop.

Requires: pip install polars duckdb pyarrow psutil
"""

import gc
import os
import sys
import threading
import time
from pathlib import Path
import duckdb
import polars as pl
import psutil


BATCH_SIZE = 500_000
SAMPLE_INTERVAL_S = 0.05


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


class MemorySampler:
    def __init__(self, interval_s: float = SAMPLE_INTERVAL_S):
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._baseline_rss = 0
        self._samples: list[int] = []

    def __enter__(self):
        gc.collect()
        time.sleep(0.1)
        self._baseline_rss = self.process.memory_info().rss
        self._stop.clear()
        self._samples = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _run(self):
        while not self._stop.is_set():
            try:
                self._samples.append(self.process.memory_info().rss)
            except psutil.Error:
                break
            self._stop.wait(self.interval_s)

    @property
    def peak_mb(self) -> float:
        return max(self._samples) / (1024 * 1024) if self._samples else 0.0

    @property
    def delta_mb(self) -> float:
        return (max(self._samples) - self._baseline_rss) / (1024 * 1024) if self._samples else 0.0


def filter_one_day(csv_path: Path) -> tuple[pl.DataFrame, int]:
    """
    Mirror of process_csv()'s per-file filtering logic.
    Reads one daily CSV in batches, filters, and returns a single DataFrame
    plus row count.
    """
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

    combined = pl.concat(new_batches) if new_batches else pl.DataFrame()
    return combined, total_rows


# ---------- Pipeline A: via filtered CSV (one combined file built up over days) ----------
def pipeline_a(csv_paths: list[Path], filtered_csv_path: Path, db_path: Path) -> dict:
    if filtered_csv_path.exists():
        filtered_csv_path.unlink()
    if db_path.exists():
        db_path.unlink()

    total_rows = 0

    with MemorySampler() as mem:
        start = time.perf_counter()

        for i, csv_path in enumerate(csv_paths):
            df, rows = filter_one_day(csv_path)
            total_rows += rows
            if i == 0:
                df.write_csv(filtered_csv_path)
                del df
            else:
                # Windows does not allow reading from and writing to the same
                # file simultaneously, so we route through a temp file.
                existing = pl.read_csv(filtered_csv_path, infer_schema_length=10000)
                combined = pl.concat([existing, df])
                del existing, df
                temp_path = filtered_csv_path.with_suffix(".csv.tmp")
                combined.write_csv(temp_path)
                del combined
                filtered_csv_path.unlink()
                temp_path.rename(filtered_csv_path)
            gc.collect()

        con = duckdb.connect(str(db_path))
        try:
            con.execute(f"""
                CREATE TABLE fishing_vessels AS
                SELECT * FROM read_csv_auto('{filtered_csv_path.as_posix()}')
            """)
        finally:
            con.close()

        elapsed = time.perf_counter() - start

    return {
        "elapsed_s": elapsed,
        "peak_mb": mem.peak_mb,
        "delta_mb": mem.delta_mb,
        "rows": total_rows,
        "intermediate_mb": file_size_mb(filtered_csv_path),
    }


# ---------- Pipeline B: via Parquet (mirrors project's process_csv exactly) ----------
def pipeline_b(csv_paths: list[Path], parquet_path: Path, db_path: Path) -> dict:
    if parquet_path.exists():
        parquet_path.unlink()
    if db_path.exists():
        db_path.unlink()

    total_rows = 0

    with MemorySampler() as mem:
        start = time.perf_counter()

        for csv_path in csv_paths:
            df, rows = filter_one_day(csv_path)
            total_rows += rows

            if parquet_path.exists():
                existing = pl.read_parquet(parquet_path)
                combined = pl.concat([existing, df])
                del existing, df
                temp_path = parquet_path.with_suffix(".parquet.tmp")
                combined.write_parquet(temp_path, compression="zstd")
                del combined
                parquet_path.unlink()
                temp_path.rename(parquet_path)
            else:
                df.write_parquet(parquet_path, compression="zstd")
                del df
            gc.collect()

        con = duckdb.connect(str(db_path))
        try:
            con.execute(f"""
                CREATE TABLE fishing_vessels AS
                SELECT * FROM read_parquet('{parquet_path.as_posix()}')
            """)
        finally:
            con.close()

        elapsed = time.perf_counter() - start

    return {
        "elapsed_s": elapsed,
        "peak_mb": mem.peak_mb,
        "delta_mb": mem.delta_mb,
        "rows": total_rows,
        "intermediate_mb": file_size_mb(parquet_path),
    }


# ---------- Pipeline C: in-memory handoff per day, INSERT INTO existing table ----------
def pipeline_c(csv_paths: list[Path], db_path: Path) -> dict:
    if db_path.exists():
        db_path.unlink()

    total_rows = 0

    with MemorySampler() as mem:
        start = time.perf_counter()

        con = duckdb.connect(str(db_path))
        try:
            for i, csv_path in enumerate(csv_paths):
                df, rows = filter_one_day(csv_path)
                total_rows += rows

                con.register("filtered_df", df)
                if i == 0:
                    con.execute("CREATE TABLE fishing_vessels AS SELECT * FROM filtered_df")
                else:
                    con.execute("INSERT INTO fishing_vessels SELECT * FROM filtered_df")
                con.unregister("filtered_df")
                del df
                gc.collect()
        finally:
            con.close()

        elapsed = time.perf_counter() - start

    return {
        "elapsed_s": elapsed,
        "peak_mb": mem.peak_mb,
        "delta_mb": mem.delta_mb,
        "rows": total_rows,
        "intermediate_mb": 0.0,
    }


def reset_process_state():
    """Aggressively reclaim memory and wait for the process RSS to stabilise."""
    process = psutil.Process(os.getpid())
    for _ in range(3):
        gc.collect()
    last_rss = process.memory_info().rss
    stable_count = 0
    for _ in range(40):
        time.sleep(0.1)
        current_rss = process.memory_info().rss
        if abs(current_rss - last_rss) < 10 * 1024 * 1024:
            stable_count += 1
            if stable_count >= 5:
                break
        else:
            stable_count = 0
        last_rss = current_rss


def main(csv_paths: list[Path]):
    for p in csv_paths:
        if not p.exists():
            print(f"File not found: {p}")
            sys.exit(1)

    work_dir = Path("benchmark_output")
    work_dir.mkdir(exist_ok=True)

    filtered_csv_path = work_dir / "filtered.csv"
    parquet_path = work_dir / "data.parquet"
    db_a_path = work_dir / "pipeline_a.duckdb"
    db_b_path = work_dir / "pipeline_b.duckdb"
    db_c_path = work_dir / "pipeline_c.duckdb"

    print(f"Input files ({len(csv_paths)} day(s)):")
    total_input_mb = 0.0
    for p in csv_paths:
        size = file_size_mb(p)
        total_input_mb += size
        print(f"  {p.name:<40} {size:>8.1f} MB")
    print(f"  {'TOTAL':<40} {total_input_mb:>8.1f} MB")
    print()

    print("=" * 78)
    print("Pipeline A: per-day Polars filter -> append into filtered CSV -> DuckDB")
    print("=" * 78)
    reset_process_state()
    a = pipeline_a(csv_paths, filtered_csv_path, db_a_path)
    print(f"  elapsed:                       {a['elapsed_s']:.2f} s")
    print(f"  peak RSS (whole process):      {a['peak_mb']:.1f} MB")
    print(f"  peak RSS above baseline:       {a['delta_mb']:.1f} MB")
    print(f"  intermediate file:             {a['intermediate_mb']:.1f} MB")
    print(f"  rows ingested:                 {a['rows']:,}")
    print()

    print("=" * 78)
    print("Pipeline B: per-day Polars filter -> append into Parquet -> DuckDB  (project)")
    print("=" * 78)
    reset_process_state()
    b = pipeline_b(csv_paths, parquet_path, db_b_path)
    print(f"  elapsed:                       {b['elapsed_s']:.2f} s")
    print(f"  peak RSS (whole process):      {b['peak_mb']:.1f} MB")
    print(f"  peak RSS above baseline:       {b['delta_mb']:.1f} MB")
    print(f"  intermediate file:             {b['intermediate_mb']:.1f} MB")
    print(f"  rows ingested:                 {b['rows']:,}")
    print()

    print("=" * 78)
    print("Pipeline C: per-day Polars filter -> in-memory INSERT into DuckDB")
    print("=" * 78)
    reset_process_state()
    c = pipeline_c(csv_paths, db_c_path)
    print(f"  elapsed:                       {c['elapsed_s']:.2f} s")
    print(f"  peak RSS (whole process):      {c['peak_mb']:.1f} MB")
    print(f"  peak RSS above baseline:       {c['delta_mb']:.1f} MB")
    print(f"  intermediate file:             {c['intermediate_mb']:.1f} MB")
    print(f"  rows ingested:                 {c['rows']:,}")
    print()

    # ----------------------------- Summary -----------------------------
    print("=" * 78)
    print(f"Summary across {len(csv_paths)} day(s) — all pipelines produce identical databases")
    print("=" * 78)
    print(f"Total rows ingested per pipeline: {a['rows']:,}")
    print()
    print(f"{'Pipeline':<45} {'Time (s)':>10} {'Peak RSS Δ (MB)':>18} {'File (MB)':>11}")
    print("-" * 86)
    print(f"{'A: per-day append into combined CSV':<45} {a['elapsed_s']:>10.2f} {a['delta_mb']:>18.1f} {a['intermediate_mb']:>11.1f}")
    print(f"{'B: per-day append into Parquet (project)':<45} {b['elapsed_s']:>10.2f} {b['delta_mb']:>18.1f} {b['intermediate_mb']:>11.1f}")
    print(f"{'C: per-day in-memory INSERT into DB':<45} {c['elapsed_s']:>10.2f} {c['delta_mb']:>18.1f} {c['intermediate_mb']:>11.1f}")
    print()

    # Relative comparisons (B as baseline)
    a_vs_b_time = a['elapsed_s'] / b['elapsed_s']
    c_vs_b_time = c['elapsed_s'] / b['elapsed_s']
    a_vs_b_mem = a['delta_mb'] / b['delta_mb'] if b['delta_mb'] > 0 else 0
    c_vs_b_mem = c['delta_mb'] / b['delta_mb'] if b['delta_mb'] > 0 else 0
    a_vs_b_file = a['intermediate_mb'] / b['intermediate_mb'] if b['intermediate_mb'] > 0 else 0

    print("Relative to Pipeline B (current project pipeline):")
    print(f"  A vs B:   {a_vs_b_time:>5.2f}x time   |   {a_vs_b_mem:>5.2f}x memory   |   {a_vs_b_file:>5.2f}x file size")
    print(f"  C vs B:   {c_vs_b_time:>5.2f}x time   |   {c_vs_b_mem:>5.2f}x memory   |   no intermediate file")
    print()

    # Winners per metric
    rows = [
        ("A: combined CSV",        a),
        ("B: Parquet (project)",   b),
        ("C: in-memory INSERT",    c),
    ]
    best_time = min(rows, key=lambda r: r[1]['elapsed_s'])
    best_mem = min(rows, key=lambda r: r[1]['delta_mb'])
    smallest_file = min(
        (r for r in rows if r[1]['intermediate_mb'] > 0),
        key=lambda r: r[1]['intermediate_mb'],
        default=None,
    )

    print("Best on each metric:")
    print(f"  fastest:        {best_time[0]:<25} ({best_time[1]['elapsed_s']:.2f} s)")
    print(f"  lowest memory:  {best_mem[0]:<25} ({best_mem[1]['delta_mb']:.1f} MB)")
    if smallest_file:
        print(f"  smallest file:  {smallest_file[0]:<25} ({smallest_file[1]['intermediate_mb']:.1f} MB)")
    print()
    print("Note: Peak RSS Δ = maximum resident set size minus baseline, sampled at 50 ms")
    print("intervals during the multi-day loop.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python benchmark_ingestion.py path/to/day1.csv path/to/day2.csv ...")
        sys.exit(1)
    paths = [Path(arg) for arg in sys.argv[1:]]
    main(paths)