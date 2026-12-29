"""Baseline: predict each flight's chance of being late from its airline alone.

Each airline's late rate comes from the training months only, then is used as
the score for every validation flight. Later models must beat this.

Validation PR-AUC (July 2025): 0.309 (random guessing is about 0.289).
"""

from split import train, val
from sklearn.metrics import average_precision_score

airline_late_rate = train.groupby("Reporting_Airline")["late"].mean()

val_scores = val["Reporting_Airline"].map(airline_late_rate)
assert val_scores.notna().all(), "an airline in val is missing from train"

score = average_precision_score(val["late"], val_scores)
print(score)