# 🏠 House Price Prediction

An end-to-end machine learning project that predicts residential property sale prices from 79 property features, using the Ames Housing dataset.

Built as an applied study connecting real-world real estate development experience with data-driven modeling.

---

## 📌 Problem

Accurately pricing a property is a core challenge in real estate. Traditional appraisal relies on expert judgment; this project asks: **how accurately can a machine learning model predict a home's sale price from its measurable characteristics** — size, quality, location, age, and condition?

Coming from a real estate development background, I built this model to compare data-driven pricing against the intuition I use in the field.

---

## 📊 Dataset

- **Source:** [Ames Housing dataset (Kaggle)](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Size:** 1,460 properties, 79 explanatory features
- **Target:** `SalePrice` (ranging from \$34,900 to \$755,000; median \$163,000)

---

## 🔧 Methodology

1. **Exploratory Analysis** — examined price distribution (right-skewed, skew = 1.88) and feature relationships.
2. **Data Cleaning** — handled missing values with domain logic: many "missing" entries actually mean the feature is absent (e.g. no pool, no garage), so they were filled as a real category rather than dropped. `LotFrontage` was imputed by neighborhood median.
3. **Feature Engineering** — created 5 new features with real estate meaning:
   - `TotalSF` — total living area (basement + floors)
   - `TotalBath` — weighted bathroom count
   - `HouseAge` — age at time of sale
   - `IsRemodeled` — renovation flag
   - `TotalPorchSF` — combined porch/deck area
4. **Target Transformation** — applied a log transform to the price to correct skew and improve model accuracy.
5. **Modeling** — trained and compared 4 models: Linear Regression, Ridge, Random Forest, Gradient Boosting.

---

## 🏆 Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | \$15,549 | \$25,468 | 0.915 |
| **Ridge Regression** | **\$16,581** | **\$25,317** | **0.916** |
| Random Forest | \$17,271 | \$30,324 | 0.880 |
| Gradient Boosting | \$16,251 | \$28,425 | 0.895 |

The best model explains **~92% of price variance**, with an average error of about **\$16,500** on a median price of \$163,000.

![Results](results.png)

---

## 💡 Key Insight

The two dominant price drivers were **Overall Quality** and **Total Square Footage** — together accounting for over 75% of the model's predictive weight. This quantitatively confirmed field intuition: build quality and usable area move price more than any single amenity.

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the analysis
python house_price_prediction.py
```

Or open `notebooks/house_price_prediction.ipynb` in Jupyter / Google Colab.

---

## 🗂️ Project Structure

```
house-price-prediction/
├── README.md
├── requirements.txt
├── house_price_prediction.py     # full pipeline
├── data/
│   ├── train.csv
│   └── data_description.txt
└── results.png                   # output visualizations
```

---

## 🛠️ Tech Stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn

---

## 📈 Possible Extensions

- Hyperparameter tuning with `GridSearchCV`
- Try XGBoost / LightGBM for stronger boosting
- Apply the pipeline to a **Saudi real estate dataset** (Riyadh / Al-Kharj) to localize the model
