"""Final test: score the saved model once on August 2025, which it has never seen.

Run after the model and threshold are fixed. Don't tune anything based on this.
"""

import joblib
from sklearn.metrics import average_precision_score, precision_score, recall_score

from split import train, test

THRESHOLD = 0.30  # chosen on July

model = joblib.load("model.joblib")
features = list(model.feature_names_in_)  # the columns it was trained on
print("features", features)

test_scores = model.predict_proba(test[features])[:, 1]
airline_rate = train.groupby("Reporting_Airline")["late"].mean()
baseline_scores = test["Reporting_Airline"].map(airline_rate)

print("random  ", test["late"].mean())
print("baseline", average_precision_score(test["late"], baseline_scores))
print("xgboost ", average_precision_score(test["late"], test_scores))

flagged = test_scores >= THRESHOLD
print("flagged  ", round(flagged.mean(), 3))
print("precision", round(precision_score(test["late"], flagged, zero_division=0), 3))
print("recall   ", round(recall_score(test["late"], flagged), 3))
print("average prediction", round(test_scores.mean(), 3))