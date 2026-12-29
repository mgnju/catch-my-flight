"""Define the label: a flight is late if it arrives 15+ minutes after schedule.

Cancelled and diverted flights are left out because they have no ArrDelay.
Checks the label against BTS's own ArrDel15 column; expect 0 mismatches.
"""

import pandas as pd

cols = [ "ArrDelay", "ArrDel15"]

flights = pd.read_csv("data/On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2025_1.csv", usecols=cols)

arrived = flights.dropna(subset=["ArrDelay"])
arrived["late"] = arrived["ArrDelay"] >= 15

print((arrived["late"] != (arrived["ArrDel15"]==1)).sum())
