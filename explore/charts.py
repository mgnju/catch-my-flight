"""Chart the share of flights arriving 15+ minutes late, by airline and by hour.

Uses one month of BTS on-time data (January 2025). Cancelled and diverted
flights are left out because they have no ArrDelay.

Saves late_by_airline.png and late_by_hour.png.

Findings:
- About 19% of flights were late overall.
- By airline, the late rate runs from 14% (HA) to 26% (F9).
- By scheduled departure hour, it climbs from about 12% at 5am to 24% at 8pm.
- Hours 0 to 4 have too few flights to trust (only 25 at 4am).
"""

import pandas as pd
import matplotlib as plt

cols = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime",
        "DepTime", "CRSArrTime", "ArrTime", "ArrDelay", "Cancelled"]


flights = pd.read_csv("data/On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2025_1.csv", usecols=cols)

arrived = flights.dropna(subset=["ArrDelay"])

# print(arrived.sample(10))
# print(len(flights) - len(arrived))

arrived["late"] = arrived["ArrDelay"] >= 15
# print(arrived.sample(10))

late_rate = arrived.groupby("Reporting_Airline")["late"].mean().sort_values(ascending=True)
# print(late_rate)

# ax = late_rate.plot.barh()
# ax.set_title('Share of flights arriving 15+ minutes late, January 2025')
# ax.set_xlabel('Share of flights late')
# ax.set_ylabel('Airline')
# ax.axvline(arrived["late"].mean(), color="gray", linestyle="--")

# ax.figure.tight_layout()
# ax.figure.savefig("images/late_by_airline.png")

arrived['dep_hour'] = arrived["CRSDepTime"] // 100

late_by_hour = arrived.groupby("dep_hour")["late"].mean()
flights_by_hour = arrived.groupby("dep_hour").size()

# print(late_by_hour)
# print(flights_by_hour)

ax = late_by_hour.plot.bar(figsize=(10, 5))
ax.set_title('Share of flights arriving 15+ minutes late per hour, January 2025')
ax.set_xlabel('Scheduled departure hour')
ax.set_ylabel('Share of flights late')
ax.axhline(arrived["late"].mean(), color="gray", linestyle="--")

ax.figure.tight_layout()
ax.figure.savefig("images/late_by_hour.png")
print(flights_by_hour)