# catch-my-flight

Predicts whether a US domestic flight will arrive 15 or more minutes late, using only what is known before departure.

The model is trained on six months of flights, tested on a later month, and served through a small FastAPI service.

## Results

Scores are PR-AUC, which measures how well a model ranks late flights above on-time ones. Accuracy would be misleading here: always guessing "on time" would have been right 77% of the time in August and never caught a late flight.

| Model               | Features                                      | July (validation) | August (test) |
| ------------------- | --------------------------------------------- | ----------------- | ------------- |
| Random guessing     | none                                          | 0.289             | 0.226         |
| Baseline            | airline's past late rate                      | 0.309             | 0.254         |
| Logistic regression | airline, hour, origin, destination            | 0.458             | not run       |
| **XGBoost**         | the same, plus distance and planned trip time | **0.480**         | **0.369**     |

August scores are lower because fewer flights were late (22.6%, against 28.9% in July). Compared with random guessing, XGBoost did about equally well in both months: 1.66 times in July and 1.64 times in August.

With a threshold of 0.30, chosen on July:

|                                            | July | August |
| ------------------------------------------ | ---- | ------ |
| Flights flagged as high risk               | 20%  | 19%    |
| Flagged flights that were late (precision) | 52%  | 41%    |
| Late flights caught (recall)               | 36%  | 35%    |

In both months, a flagged flight was 1.8 times as likely as average to be late.

**More data made the biggest difference.** An earlier XGBoost model, trained on 17 days of January, scored 0.389 on the same July flights.

## What the data shows

The share of flights arriving late depends heavily on the month:

| 2025 | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug |
| ---- | --- | --- | --- | --- | --- | --- | --- | --- |
| Late | 19% | 21% | 20% | 20% | 24% | 28% | 29% | 23% |

Lateness also builds through the day. In January it went from about 12% at 5am to 24% at 8pm, and in July from 8% to 45%. A likely reason is that one late flight delays the plane's next ones. The charts below cover January, where hours 0 to 4 have too few flights to trust (only 25 at 4am).

![Share of flights late by scheduled departure hour](images/late_by_hour.png)

In January, airlines ranged from 14% (HA) to 26% (F9).

![Share of flights late by airline](images/late_by_airline.png)

## How it works

- **Data:** eight months (January to August 2025, 4.68 million flights) of [on-time performance data](https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD) from the Bureau of Transportation Statistics (BTS).
- **Label:** a flight is late if `ArrDelay >= 15`, which matches BTS's own `ArrDel15` column. Cancelled and diverted flights are left out because they have no arrival delay.
- **Features:** only columns known before departure. Columns such as `DepDelay` and `TaxiOut` are left out because they are only known afterwards.
- **Split:** by date, so the model is always tested on later flights than it learned from.

| Part       | Dates (2025)    | Flights   | Late  |
| ---------- | --------------- | --------- | ----- |
| Train      | Jan 1 to Jun 30 | 3,385,822 | 21.9% |
| Validation | Jul 1 to Jul 31 | 612,811   | 28.9% |
| Test       | Aug 1 to Aug 31 | 593,733   | 22.6% |

Day of the week was tried and dropped, because it didn't improve the July score (0.475 with it, 0.476 without).

## Limitations

- **Many flagged flights are not late.** In August, about 6 in 10 were on time.
- **The probabilities don't follow the season.** The model predicts about 22% late on average. That matched August but was too low for July, when 29% were late.
- **September to December are untested.** The model has never seen autumn or the winter holidays.
- **The model can't see the day itself**, such as weather or delays already building up.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

mkdir -p data
for m in 1 2 3 4 5 6 7 8; do
  curl -fL -o "data/2025_0$m.zip" "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_$m.zip" &&
  unzip -o -q "data/2025_0$m.zip" '*.csv' -d data
done

python3 training/prepare.py      # combines the months into data/flights.parquet
python3 training/boosted.py      # trains, scores on July and saves model.joblib
python3 training/predict_one.py  # scores one example flight
```

The data needs about 2.5 GB of disk space. Run every script from the project folder, because the data and model paths start there.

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
{ "probability": 0.363, "high_risk": true }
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

| File                       | What it does                                               |
| -------------------------- | ---------------------------------------------------------- |
| `explore/look.py`          | Prints 10 random flights                                   |
| `explore/charts.py`        | Draws the two January charts                               |
| `explore/label.py`         | Checks the "late" label against BTS's own                  |
| `training/prepare.py`      | Combines the monthly files into one Parquet file           |
| `training/split.py`        | Splits the flights by date; the model files import from it |
| `training/baseline.py`     | Scores the airline-only baseline                           |
| `training/logistic.py`     | Trains and scores logistic regression                      |
| `training/boosted.py`      | Trains and scores XGBoost, then saves it                   |
| `training/score_august.py` | Scores the saved model on the test month                   |
| `training/predict_one.py`  | Loads the saved model and scores one flight                |
| `app.py`                   | Serves the saved model with FastAPI                        |
| `tests/test_app.py`        | Tests the API                                              |
