"""Combine the monthly BTS files into one small Parquet file."""

from glob import glob

import pandas as pd

cols = ["Reporting_Airline", "Origin", "Dest", "CRSDepTime", "CRSArrTime",
        "DayOfWeek", "Distance", "CRSElapsedTime", "FlightDate", "ArrDelay"]

months = []
for path in sorted(glob("data/On_Time_*.csv")):
    print("reading", path)
    months.append(pd.read_csv(path, usecols=cols))
    
flights = pd.concat(months, ignore_index=True)
flights.to_parquet("data/flights.parquet")
# Number of flights per month
print(flights["FlightDate"].str[:7].value_counts().sort_index())
    
arrived = flights.dropna(subset=["ArrDelay"])
late = arrived["ArrDelay"] >= 15
print(late.groupby(arrived["FlightDate"].str[:7]).mean())