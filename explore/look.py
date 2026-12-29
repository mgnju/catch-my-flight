"""Look at 10 random flights from one month of BTS on-time data (January 2025).

Each row is one scheduled flight. CRS columns are the plan; DepTime, ArrTime,
ArrDelay and Cancelled are only known afterwards. Cancelled flights have no
ArrDelay (NaN).
"""

import pandas as pd

cols = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime",
        "DepTime", "CRSArrTime", "ArrTime", "ArrDelay", "Cancelled"]


df = pd.read_csv("data/On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2025_1.csv", usecols=cols)

# print(df.head())
print(df.shape)
print(df.sample(10))