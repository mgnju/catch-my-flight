import joblib
import pandas as pd

model = joblib.load("model.joblib")

flight = pd.DataFrame([{
    "Reporting_Airline": "F9", "dep_hour": 6, "Origin": "MCO", "Dest": "DTW",
    "Distance": 957, "CRSElapsedTime": 160,
}])

print(model.predict_proba(flight)[0, 1])