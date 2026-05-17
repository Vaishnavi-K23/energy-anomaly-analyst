from pathlib import Path

import pandas as pd


DATASET_ROOT = Path("data/raw")
METADATA_XLSX = DATASET_ROOT / "metadata.xlsx"
METADATA_CSV = DATASET_ROOT / "metadata.csv"
CYCLE_DATA_DIR = DATASET_ROOT / "data"


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, engine="openpyxl")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def find_metadata_path() -> Path:
    if METADATA_XLSX.exists():
        return METADATA_XLSX
    if METADATA_CSV.exists():
        return METADATA_CSV
    raise FileNotFoundError(
        f"Could not find metadata.xlsx or metadata.csv under {DATASET_ROOT}"
    )


def find_cycle_file(stem: str) -> Path:
    xlsx_path = CYCLE_DATA_DIR / f"{stem}.xlsx"
    csv_path = CYCLE_DATA_DIR / f"{stem}.csv"
    if xlsx_path.exists():
        return xlsx_path
    if csv_path.exists():
        return csv_path
    raise FileNotFoundError(f"Could not find {stem}.xlsx or {stem}.csv in {CYCLE_DATA_DIR}")


def main() -> None:
    metadata_path = find_metadata_path()
    metadata = read_table(metadata_path)

    print(f"Metadata file: {metadata_path}")
    print("Metadata columns:")
    print(list(metadata.columns))
    print("\nFirst 10 metadata rows:")
    print(metadata.head(10).to_string(index=False))

    for stem in ("00001", "00002", "00003"):
        cycle_path = find_cycle_file(stem)
        cycle_data = read_table(cycle_path)
        print(f"\nCycle file: {cycle_path}")
        print("Cycle columns:")
        print(list(cycle_data.columns))
        print("\nFirst 5 cycle rows:")
        print(cycle_data.head(5).to_string(index=False))

    xlsx_count = len(list(CYCLE_DATA_DIR.glob("*.xlsx")))
    csv_count = len(list(CYCLE_DATA_DIR.glob("*.csv")))
    print(f"\nTotal number of Excel files in data/ folder: {xlsx_count}")
    if csv_count:
        print(f"Total number of CSV files in data/ folder: {csv_count}")


if __name__ == "__main__":
    main()
