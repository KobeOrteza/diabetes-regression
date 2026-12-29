# diabetes-regression

Predict diabetes progression and compare regression models on held-out data.

## How it works

Linear, ridge and random forest regression are fitted on 75% of the data and scored on the rest.

## Run

```bash
pip install -r requirements.txt
python main.py
python -m unittest
```

## Example output

```
LinearRegression         MAE  41.55  R2 0.485
Ridge                    MAE  41.55  R2 0.492
RandomForestRegressor    MAE  42.66  R2 0.474
```

## Limitations

An R2 near 0.5 is weak: these features explain only about half of the variation.
