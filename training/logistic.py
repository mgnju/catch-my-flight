"""Logistic regression: predict each flight's chance of being late.

Uses airline, departure hour, origin and destination, all one-hot encoded.
Trains on the training weeks and scores on validation.

Validation PR-AUC: 0.268 (the airline-only baseline is 0.236).
DayOfWeek was tried and dropped: it lowered the score to 0.260.
"""

from split import train, val
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score

features = ["Reporting_Airline", "dep_hour", "Origin", "Dest"]

X_train = train[features]  # what the model sees
y_train = train["late"] # the correct answer

print(X_train.shape)

# Very few days listed
# print(train.groupby("DayOfWeek")["FlightDate"].nunique())

# Thin data makes the feature less useful, because the model can't tell
# real pattern from luck - helps because big airports make pattern reliable
# print(train["Origin"].value_counts())

model = make_pipeline(OneHotEncoder(handle_unknown="ignore"),
                      LogisticRegression(max_iter=1000))

model.fit(X_train, y_train)

probabilities = model.predict_proba(val[features])
# print(probabilities[:3])

val_scores = probabilities[:, 1]
score = average_precision_score(val["late"], val_scores)
print(score)