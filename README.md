# Uber fare prediction

Predicts the price of a ride from its pickup point, drop-off point and time, and compares two models on 200,000 public ride records.

**Result:** a random forest cut the average error (RMSE) from $2.13 to $1.87 against linear regression, on 33,804 trips it had never seen.

| Model | R2 | RMSE | MAE |
|---|---|---|---|
| Linear regression | 0.673 | $2.13 | $1.52 |
| **Random forest (100 trees)** | **0.748** | **$1.87** | **$1.30** |

*These scores are for trips with fares up to about $22 and distances up to about 6.5 km. See [Limits](#limits).*

![R2 and RMSE of linear regression and random forest](docs/images/model-comparison.png)

## How it works

```mermaid
flowchart LR
    A["200,000 raw rides"] --> B["Clean: drop missing<br/>and impossible rows"]
    B --> C["Add distance and<br/>time features"]
    C --> D["Remove outliers<br/>with the IQR rule"]
    D --> E["169,019 rides"]
    E --> F["80% train<br/>135,215 rides"]
    E --> G["20% test<br/>33,804 rides"]
    F --> H["Linear regression<br/>and random forest"]
    H --> I["Compare R2,<br/>RMSE and MAE"]
    G --> I
```

1. **Clean:** removes missing values, fares of zero or less, impossible coordinates, trips of zero distance, and passenger counts outside 1 to 6.
2. **Add features:** works out the trip distance in km from the two coordinates (haversine formula), and splits the pickup time into hour, day, month, year and weekday.
3. **Remove outliers:** drops fares above $22.25 and distances above 6.51 km, using the interquartile range.
4. **Train and compare:** fits both models on the same 80/20 split and scores them on the same test trips.

| Before removing outliers | After |
|---|---|
| ![Box plots before](docs/images/outliers-before.png) | ![Box plots after](docs/images/outliers-after.png) |

## What the data shows

- **Distance matters most.** Its correlation with the fare is 0.80. The next highest, the year, is 0.17.
- **Time of day adds little on its own.** The hour has a correlation of 0.01 with the fare.
- **The forest scored higher on the same features.** Unlike a straight line, it can learn curves and combinations, such as a price that changes with both distance and place.

<details>
<summary>Correlation matrix</summary>

![Correlation matrix](docs/images/correlation.png)

</details>

## Limits

- **Short trips only.** The outlier step removes expensive and long trips before the split, so the scores don't apply to them.
- **One split, no tuning.** There is no cross-validation, and both models use default settings.
- **Old, public data.** The rides are from 2009 to 2015, from a public [Kaggle dataset](https://www.kaggle.com/datasets/yasserh/uber-fares-dataset). It isn't Uber's own live data.

## Run it

You need Python 3. The dataset (`uber.csv`) is already in this repo.

```bash
git clone https://github.com/prasadxa/uber_agent.git
cd uber_agent
pip install -r requirements.txt
jupyter notebook uber_fare_prediction.ipynb
```

To run it without a notebook, use `python uber_fare_prediction.py`.

| File | What it is |
|---|---|
| [`uber_fare_prediction.ipynb`](uber_fare_prediction.ipynb) | The full analysis, with saved outputs and charts |
| [`uber_fare_prediction.py`](uber_fare_prediction.py) | The same steps as one script |
| [`uber_fare_prediction_doc.html`](uber_fare_prediction_doc.html) | A written walkthrough of each step |

**Tools:** Python, pandas, NumPy, scikit-learn, seaborn, Matplotlib

Made by [Prasad Dhanade](https://github.com/prasadxa) as machine learning coursework.
