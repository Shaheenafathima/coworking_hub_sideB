
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent

FILES = [
    "4_workspace_utilization_dataset.csv",
    "facility_usage_log.csv",
    "facility_inventory_maintenance.csv",
]

for filename in FILES:
    path = BASE / filename
    print("\n" + "=" * 75)
    print("FILE:", filename)

    if not path.exists():
        print("NOT FOUND:", path)
        continue

    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.astype(str).str.strip()

    print("Shape:", df.shape)
    print("\nColumns and data types:")
    print(df.dtypes.to_string())

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False).head(15).to_string())

    print("\nPotential targets:")
    for col in df.columns:
        name = col.lower()
        if any(word in name for word in [
            "utilization", "occupancy", "occupied",
            "demand", "usage", "cost", "quantity"
        ]):
            print(f"\n--- {col} ---")
            print("Unique values:", df[col].nunique(dropna=True))
            print("Sample values:", df[col].dropna().head(8).tolist())

            numeric = pd.to_numeric(df[col], errors="coerce")
            if numeric.notna().sum() > 0:
                print(numeric.describe().to_string())

    print("\nPotential date columns:")
    for col in df.columns:
        if any(word in col.lower() for word in [
            "date", "time", "timestamp"
        ]):
            parsed = pd.to_datetime(df[col], errors="coerce")
            print(
                col,
                "| valid dates:", int(parsed.notna().sum()),
                "| earliest:", parsed.min(),
                "| latest:", parsed.max()
            )

print("\nInspection finished. Original CSV files were not modified.")
