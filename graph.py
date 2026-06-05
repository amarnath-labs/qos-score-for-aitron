

import matplotlib.pyplot as plt
import pandas as pd
import json
from db_connection import engine

final_df = pd.read_sql("""
SELECT der_name, mqtt_time, readings_data
FROM der_readings_new
""", engine)

# Assuming final_df is already created from the df above
final_df["current_imbalance"].hist(bins=50)

plt.title("Current Imbalance Distribution")
plt.xlabel("Current Imbalance")
plt.ylabel("Count")
plt.show()

chiller = (
    final_df[final_df["der_name"] == "Chiller 1"]
    .set_index("mqtt_time")
    .sort_index()
)

hourly = chiller["current_average"].resample("1H").mean()

plt.figure(figsize=(14,5))
plt.plot(hourly.index, hourly.values)
plt.title("Chiller 1 Hourly Average Current")
plt.xlabel("Time")
plt.ylabel("Current")
plt.grid(True)
plt.show()