import pandas as pd

# Known before departure, so safe to use as features.
# Left out: DepDelay, TaxiOut, ActualElapsedTime, WeatherDelay (only known
# afterwards) and Tail_Number (planes can be swapped at the last minute).
features = ["Reporting_Airline", "Origin", "Dest", "CRSDepTime", "CRSArrTime",
            "DayOfWeek", "Distance", "CRSElapsedTime"]

# FlightDate is for splitting and ArrDelay is for making the label. Not features.
cols = features + ["FlightDate", "ArrDelay"]

# For training
# flights = pd.read_csv("data/On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2025_1.csv", usecols=cols)

flights = pd.read_parquet("data/flights.parquet")

arrived = flights.dropna(subset=["ArrDelay"])
arrived["late"] = arrived["ArrDelay"] >= 15
arrived["dep_hour"] = arrived["CRSDepTime"] // 100

# train = arrived[arrived["FlightDate"] <= "2025-01-17"]
# val = arrived[("2025-01-18" <= arrived["FlightDate"]) & (arrived["FlightDate"] <= "2025-01-24")]
# test = arrived[("2025-01-25" <= arrived["FlightDate"]) & (arrived["FlightDate"] <= "2025-01-31")]

train = arrived[arrived["FlightDate"] <= "2025-06-30"]
val = arrived[("2025-07-01" <= arrived["FlightDate"]) & (arrived["FlightDate"] <= "2025-07-31")]
test = arrived[("2025-08-01" <= arrived["FlightDate"]) & (arrived["FlightDate"] <= "2025-08-31")]

if __name__ == "__main__":
    print("Train")
    print(len(train), train["FlightDate"].min(), train["FlightDate"].max(), train["late"].mean())
    print("Validation")
    print(len(val), val["FlightDate"].min(), val["FlightDate"].max(), val["late"].mean())
    print("Test")
    print(len(test), test["FlightDate"].min(), test["FlightDate"].max(), test["late"].mean())
