# King County House Prices - Regression

Project for my data science course. The goal was to predict house sale prices in King County, WA
(Seattle area) and compare Linear Regression, Ridge and Lasso.

## Data

[House Sales in King County, USA](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction) from Kaggle.
21,613 sales from May 2014 to May 2015, with size, number of rooms, grade, condition, year built,
location, etc. The csv is in the `data/` folder.

## What I did

- Cleaned some impossible rows (a house with 33 bedrooms, houses with 0 bathrooms)
- Exploration: price distribution, correlations, prices on the map
- Created new features: distance to the Space Needle, house age, years since renovation,
  basement flag, log of the sqft columns and zip code dummies
- Trained the models on log(price), with scaling inside a sklearn pipeline
- Chose alpha for Ridge and Lasso with 5-fold cross validation
- Compared the models with R², MAE and RMSE on a test set (25%)

## Results (test set)

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Baseline (only sqft_living) | 0.499 | $172,516 | $262,880 |
| Linear Regression | 0.887 | $72,677 | $124,843 |
| Ridge | 0.887 | $72,668 | $124,828 |
| Lasso | 0.887 | $72,673 | $124,767 |

Main takeaways:
- Feature engineering made a much bigger difference than the choice of model.
- Location matters as much as size. Distance from downtown and zip code are some of the
  strongest predictors.
- There was almost no overfitting, so Ridge and Lasso gave practically the same result as the
  normal linear regression.

## How to run

```
pip install -r requirements.txt
jupyter notebook Housing_Prices_King_County.ipynb
```

It also runs on Google Colab, just upload `kc_house_data.csv` to `/content`.
