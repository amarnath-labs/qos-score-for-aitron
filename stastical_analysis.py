import pandas as pd
import json
from db_connection import engine
from flatten_data import get_flattened_data

# --------------------------------------------------
# Load flattened data
# --------------------------------------------------
df = get_flattened_data()

# --------------------------------------------------
# Dataset overview
# --------------------------------------------------
print("\nRows:", len(df))
print("Columns:", len(df.columns))

print("\nShape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

# --------------------------------------------------
# Sample records
# --------------------------------------------------
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

print("\nFirst 10 Records:")
print(
    df.head(10).to_string(
        max_cols=10
    )
)

# --------------------------------------------------
# Missing values
# --------------------------------------------------
print("\nMissing Values:")
print(
    df.isna()
      .sum()
      .sort_values(ascending=False)
)

# --------------------------------------------------
# DER counts
# --------------------------------------------------
print("\nDER Counts:")
print(
    df["der_name"]
      .value_counts()
)

# --------------------------------------------------
# Current imbalance statistics
# --------------------------------------------------
print("\nCurrent Imbalance Stats:")
print(
    df["current_imbalance"]
      .describe()
)

# --------------------------------------------------
# Export CSV
# --------------------------------------------------
df.to_csv(
    r"C:\Users\amarn\Downloads\QOS\chiller_analytics.csv",
    index=False
)

print("\nCSV exported successfully.")

import pandas as pd

# Ensure datetime type
df["datetime"] = pd.to_datetime(df["datetime"])

# Extract date and time
df["date"] = df["datetime"].dt.date
df["time"] = df["datetime"].dt.time

# Sort by DER, date, and time
df_sorted = df.sort_values(
    ["der_name", "date", "time"]
)

print(
    df_sorted[
        ["der_name", "date", "time"]
    ].head(100)
)