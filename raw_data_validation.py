import pandas as pd
import json
from db_connection import engine

# Count records by DER
count_df = pd.read_sql("""
SELECT der_name,
       COUNT(*) AS records
FROM der_readings_new
GROUP BY der_name
ORDER BY records DESC
""", engine)

print(count_df)

# Sample JSON
sample_df = pd.read_sql("""
SELECT readings_data
FROM der_readings_new
LIMIT 5
""", engine)

print("\nRaw JSON:")
print(sample_df.iloc[0]["readings_data"])

print("\nParsed JSON:")
print(
    json.loads(
        sample_df.iloc[0]["readings_data"]
    )
)

# Null check
null_df = pd.read_sql("""
SELECT *
FROM der_readings_new
WHERE readings_data IS NULL
""", engine)

print("\nNull Rows:", len(null_df))