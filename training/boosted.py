"""XGBoost model: predict each flight's chance of being late.

Text columns are one-hot encoded; number columns are passed through as they are.
Prints PR-AUC for train and validation, then saves the model to model.joblib.
Compare models on validation only.

Validation PR-AUC (July 2025): 0.480.
"""

from split import train, val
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
                      XGBClassifier(n_estimators=200, max_depth=8,
                                    learning_rate=0.1, random_state=42))

model.fit(X_train, y_train)

probabilities = model.predict_proba(val[features])

val_scores = probabilities[:, 1]
train_scores = model.predict_proba(train[features])[:, 1]
print("train", average_precision_score(train["late"], train_scores))
print("val", average_precision_score(val["late"], val_scores))

# For deciding the threshold value
# for threshold in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
#     flagged = val_scores >= threshold
#     precision = precision_score(val["late"], flagged, zero_division=0)
#     recall = recall_score(val["late"], flagged)
#     print(threshold, round(flagged.mean(), 3), round(precision, 3), round(recall, 3))

joblib.dump(model, "model.joblib")
