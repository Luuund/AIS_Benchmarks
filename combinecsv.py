# combine_csvs.py
"""
Combine all CSV files in ./data/ into a single CSV file.

Usage:
    python combine_csvs.py

The header from the first file is kept; headers from subsequent files
are skipped. Output is written to ./data/combined.csv.
"""

import sys
from pathlib import Path


DATA_DIR = Path("data")
OUTPUT_PATH = DATA_DIR / "combined.csv"
CHUNK_SIZE = 64 * 1024 * 1024  # 64 MB per read — adjust if memory is tight


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def main():
    if not DATA_DIR.exists():
        print(f"Directory not found: {DATA_DIR}")
        sys.exit(1)

    # Find all CSV files except the output itself, sorted for predictable order
    csv_files = sorted(
        f for f in DATA_DIR.glob("*.csv")
        if f.resolve() != OUTPUT_PATH.resolve()
    )

    if not csv_files:
        print(f"No CSV files found in {DATA_DIR}")
        sys.exit(1)

    print(f"Found {len(csv_files)} CSV file(s) to combine:")
    total_input_mb = 0.0
    for f in csv_files:
        size = file_size_mb(f)
        total_input_mb += size
        print(f"  {f.name:<40} {size:>8.1f} MB")
    print(f"  {'TOTAL':<40} {total_input_mb:>8.1f} MB")
    print()

    # Remove any pre-existing combined file
    if OUTPUT_PATH.exists():
        print(f"Removing existing {OUTPUT_PATH}")
        OUTPUT_PATH.unlink()

    print(f"Writing combined output to {OUTPUT_PATH}")

    header_written = False
    total_rows = 0

    with open(OUTPUT_PATH, "wb") as out_f:
        for i, csv_path in enumerate(csv_files, start=1):
            print(f"  [{i}/{len(csv_files)}] appending {csv_path.name}...", end="", flush=True)

            with open(csv_path, "rb") as in_f:
                # Read and (conditionally) write the header line
                header = in_f.readline()
                if not header_written:
                    out_f.write(header)
                    header_written = True
                # Skip the header for subsequent files, then stream the rest

                # Stream the remaining bytes in chunks
                while True:
                    chunk = in_f.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out_f.write(chunk)

            # Rough row count (approximate, just for visibility)
            print(" done.")

    output_mb = file_size_mb(OUTPUT_PATH)
    print()
    print(f"Combined file written: {OUTPUT_PATH}")
    print(f"  size: {output_mb:.1f} MB")
    print(f"  source files combined: {len(csv_files)}")


if __name__ == "__main__":
    main()