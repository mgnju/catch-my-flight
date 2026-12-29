# catch-my-flight

Predicts whether a US domestic flight will arrive 15 or more minutes late, using only what is known before departure.

This is a practice project for learning ML step by step. The model is trained, tested on a later week, and served through a small FastAPI service.

## Results

Scores are PR-AUC, which measures how well a model ranks late flights above on-time ones. Accuracy would be misleading here: always guessing "on time" is right about 81% of the time and never catches a late flight.

| Model               | Features                                      | Validation | Test      |
| ------------------- | --------------------------------------------- | ---------- | --------- |
| Random guessing     | none                                          | 0.205      | 0.116     |
| Baseline            | airline's past late rate                      | 0.236      | 0.131     |
| Logistic regression | airline, hour, origin, destination            | 0.268      | not run   |
| **XGBoost**         | the same, plus distance and planned trip time | **0.286**  | **0.152** |

Test scores are lower for every model because late flights were rarer that week (11.6%, against 20.5% in validation). XGBoost still beats the baseline.

With a threshold of 0.30, chosen on validation:

|                                            | Validation | Test |
| ------------------------------------------ | ---------- | ---- |
| Flights flagged as late                    | 9.7%       | 9.6% |
| Flagged flights that were late (precision) | 34%        | 18%  |
| Late flights caught (recall)               | 16%        | 15%  |

## What the data shows

About 19% of flights arrived late in January 2025.

Lateness builds through the day, from about 12% at 5am to 24% at 8pm. A likely reason is that one late flight delays the plane's next ones. Hours 0 to 4 have too few flights to trust (only 25 at 4am).

![Share of flights late by scheduled departure hour](images/late_by_hour.png)

Airlines range from 14% (HA) to 26% (F9).

![Share of flights late by airline](images/late_by_airline.png)

## How it works

- **Data:** one month (January 2025, 539,747 flights) of [on-time performance data](https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD) from the Bureau of Transportation Statistics (BTS).
- **Label:** a flight is late if `ArrDelay >= 15`, which matches BTS's own `ArrDel15` column. Cancelled and diverted flights are left out because they have no arrival delay.
- **Features:** only columns known before departure. Columns such as `DepDelay` and `TaxiOut` are left out because they are only known afterwards.
- **Split:** by date, so the model is always tested on later flights than it learned from.

| Part       | Dates        | Flights | Late  |
| ---------- | ------------ | ------- | ----- |
| Train      | Jan 1 to 17  | 289,991 | 21.0% |
| Validation | Jan 18 to 24 | 113,791 | 20.5% |
| Test       | Jan 25 to 31 | 118,487 | 11.6% |

Day of the week was tried and dropped. It lowered the logistic regression score from 0.268 to 0.260, probably because the training data has only two or three of each weekday.

## Limitations

- **Most flagged flights are not late.** Even on validation, about two in three were on time.
- **The probabilities run high in calm weeks.** On the test week the model predicted 21% late on average, but 11.6% were.
- **One month is little data.** It covers a single January, so other seasons are untested.
- **The model can't see the day itself**, such as weather or delays already building up.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

mkdir -p data
curl -fL -o data/2025_01.zip "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_1.zip"
unzip data/2025_01.zip -d data

python3 training/boosted.py      # trains, scores and saves model.joblib
python3 training/predict_one.py  # scores one example flight
```

Run every script from the project folder, because the data and model paths start there.

## Use the API

Train the model first, as above. Then start the server from the project folder:

```bash
python3 -m uvicorn app:app --reload
```

Send it a flight:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"airline": "F9", "origin": "MCO", "dest": "DTW", "departure": "20:10", "distance": 957, "planned_minutes": 160}'
```

```json
{"probability": 0.313, "high_risk": true}
```

The probability is rounded here, and may change slightly if you retrain the model.

| Field             | Meaning                                          |
| ----------------- | ------------------------------------------------ |
| `airline`         | Two-character airline code, such as `F9`         |
| `origin`, `dest`  | Three-letter airport codes, such as `MCO`        |
| `departure`       | Scheduled departure in local time, 24-hour clock |
| `distance`        | Miles between the airports                       |
| `planned_minutes` | Scheduled length of the trip, in minutes         |

`high_risk` is true when the probability is 0.30 or more. Read it as "more likely than usual to be late", not "will be late" (see [Limitations](#limitations)).

Codes can be upper or lower case. Airlines and airports the model hasn't seen are rejected with a 422 error, and so are distances or times of 0 or less.

Interactive docs are at `http://127.0.0.1:8000/docs`, and `GET /health` shows whether the server is up.

## Run the tests

```bash
python3 -m pytest
```

The tests need `model.joblib`, so train the model first.

## Files

| File                      | What it does                                                         |
| ------------------------- | -------------------------------------------------------------------- |
| `explore/look.py`         | Prints 10 random flights                                             |
| `explore/charts.py`       | Charts the late rate                                                 |
| `explore/label.py`        | Checks the "late" label against BTS's own                            |
| `training/split.py`       | Splits the flights by date; the model files import from it           |
| `training/baseline.py`    | Scores the airline-only baseline                                     |
| `training/logistic.py`    | Trains and scores logistic regression                                |
| `training/boosted.py`     | Trains and scores XGBoost, including on the test week, then saves it |
| `training/predict_one.py` | Loads the saved model and scores one flight                          |
| `app.py`                  | Serves the saved model with FastAPI                                  |
| `tests/test_app.py`       | Tests the API                                                        |
