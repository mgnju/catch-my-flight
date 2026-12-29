"""XGBoost model: predict each flight's chance of being late.

Text columns are one-hot encoded; number columns are passed through as they are.
Prints PR-AUC for train and validation. Compare models on validation only.
"""

from split import train, val, test
from xgboost import XGBClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.compose import make_column_transformer
import joblib

THRESHOLD = 0.30  # chosen on validation

categorical = ["Reporting_Airline", "dep_hour", "Origin", "Dest"]
numeric = ["Distance", "CRSElapsedTime"]
features = categorical + numeric

X_train = train[features]  # what the model sees
y_train = train["late"] # the correct answer

preprocess = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore"), categorical),
    remainder="passthrough",
)

model = make_pipeline(preprocess,
                      XGBClassifier(n_estimators=200, max_depth=6,
                                    learning_rate=0.1, random_state=42))

model.fit(X_train, y_train)

probabilities = model.predict_proba(val[features])

val_scores = probabilities[:, 1]
train_scores = model.predict_proba(train[features])[:, 1]
print("train", average_precision_score(train["late"], train_scores))
print("val", average_precision_score(val["late"], val_scores))

# For deciding the threshold value
# for threshold in [0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
#     flagged = val_scores >= threshold
#     precision = precision_score(val["late"], flagged, zero_division=0)
#     recall = recall_score(val["late"], flagged)
#     print(threshold, round(flagged.mean(), 3), round(precision, 3), round(recall, 3))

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

joblib.dump(model, "model.joblib")