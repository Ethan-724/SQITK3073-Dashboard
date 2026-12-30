from pathlib import Path
import sqlite3
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROD_CSV = DATA_DIR / "productivity_state.csv"
WAGES_CSV = DATA_DIR / "wages_real_state.csv"
DB_PATH = BASE_DIR / "analytics.db"
TABLE_NAME = "state_labour_metrics"

EXCLUDED_REGIONS = ["Malaysia", "Supra"]
TARGET_SERIES = "abs"
TARGET_SECTOR = "p0"


def load_raw_data(prod_path: Path, wages_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    for file_path in (prod_path, wages_path):
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing required CSV file: {file_path}\n"
                f"Expected location: {DATA_DIR}"
            )

    return pd.read_csv(prod_path), pd.read_csv(wages_path)


def clean_productivity(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.dropna(subset=["state", "date"]).copy()
    cleaned["state"] = cleaned["state"].astype(str).str.strip()
    cleaned["series"] = cleaned["series"].astype(str).str.strip()
    cleaned["sector"] = cleaned["sector"].astype(str).str.strip()
    cleaned["year"] = pd.to_datetime(cleaned["date"], errors="coerce").dt.year
    cleaned["output_employment"] = pd.to_numeric(
        cleaned["output_employment"], errors="coerce"
    )

    cleaned = cleaned[
        (cleaned["series"] == TARGET_SERIES)
        & (cleaned["sector"] == TARGET_SECTOR)
        & (~cleaned["state"].isin(EXCLUDED_REGIONS))
    ]

    cleaned = cleaned[["state", "year", "sector", "output_employment"]].dropna(
        subset=["state", "year"]
    )
    cleaned["year"] = cleaned["year"].astype(int)
    return cleaned


def clean_wages(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.dropna(subset=["state", "date"]).copy()
    cleaned["state"] = cleaned["state"].astype(str).str.strip()
    cleaned["year"] = pd.to_datetime(cleaned["date"], errors="coerce").dt.year
    cleaned["wages_median_real"] = pd.to_numeric(
        cleaned["wages_median_real"], errors="coerce"
    )
    cleaned["wages_mean_real"] = pd.to_numeric(
        cleaned["wages_mean_real"], errors="coerce"
    )

    cleaned = cleaned[~cleaned["state"].isin(EXCLUDED_REGIONS)]

    cleaned = cleaned[
        ["state", "year", "wages_median_real", "wages_mean_real"]
    ].dropna(subset=["state", "year"])
    cleaned["year"] = cleaned["year"].astype(int)
    return cleaned


def merge_and_engineer(prod_df: pd.DataFrame, wages_df: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(
        prod_df,
        wages_df,
        on=["state", "year"],
        how="inner",
        validate="one_to_one",
    )
    merged = merged.sort_values(["state", "year"]).reset_index(drop=True)

    mean_wage_nonzero = merged["wages_mean_real"].replace(0, float("nan"))
    merged["prod_to_mean_wage"] = (
        merged["output_employment"] / mean_wage_nonzero
    ).round(4)

    return merged


def save_to_sqlite(df: pd.DataFrame, db_path: Path, table_name: str) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(f"DROP TABLE IF EXISTS {table_name}")
        conn.execute(
            f"""
            CREATE TABLE {table_name} (
                state TEXT NOT NULL,
                year INTEGER NOT NULL,
                sector TEXT NOT NULL,
                output_employment REAL,
                wages_median_real REAL,
                wages_mean_real REAL,
                prod_to_mean_wage REAL,
                PRIMARY KEY (state, year)
            )
            """
        )
        df.to_sql(table_name, conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()


def verify_database(db_path: Path, table_name: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        summary = pd.read_sql_query(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT state) AS total_states,
                MIN(year) AS min_year,
                MAX(year) AS max_year
            FROM {table_name}
            """,
            conn,
        )
        df_check = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    finally:
        conn.close()

    null_counts = df_check.isna().sum()
    duplicate_keys = df_check.duplicated(subset=["state", "year"]).sum()

    print(f"[SUCCESS] Database built: {db_path.name}")
    print(f"[INFO] Table name: {table_name}")
    print("\n--- Summary ---")
    print(summary.to_string(index=False))
    print(f"\nDuplicate (state, year) keys: {duplicate_keys}")
    print(f"Total missing values: {int(null_counts.sum())}")
    if null_counts.sum() > 0:
        print(null_counts[null_counts > 0].to_string())
    print("\n--- Sample Rows ---")
    print(df_check.head(5).to_string(index=False))

def main() -> None:
    raw_prod, raw_wages = load_raw_data(PROD_CSV, WAGES_CSV)
    prod_clean = clean_productivity(raw_prod)
    wages_clean = clean_wages(raw_wages)
    final_df = merge_and_engineer(prod_clean, wages_clean)

    save_to_sqlite(final_df, DB_PATH, TABLE_NAME)
    verify_database(DB_PATH, TABLE_NAME)

if __name__ == "__main__":
    main()